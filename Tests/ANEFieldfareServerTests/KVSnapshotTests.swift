import Darwin
import Foundation
import Metal
import Testing
@testable import ANEFieldfareHotpath
@testable import ANEFieldfareServerCore

@Suite struct KVSnapshotTests {
    /// The first word of `position`'s K (`value` 0) or V (1) row in `layer`.
    private static func word(_ kv: KVCacheManager, layer: Int, position: Int, value: Int,
                             storing new: UInt32? = nil) -> UInt32 {
        let slot = value == 0 ? kv.kSlot(layer: layer, position: position) : kv.vSlot(layer: layer, position: position)
        if let new { unsafe slot.buffer.contents().storeBytes(of: new, toByteOffset: slot.offset, as: UInt32.self) }
        return unsafe slot.buffer.contents().load(fromByteOffset: slot.offset, as: UInt32.self)
    }

    private static func stamp(layer: Int, position: Int, value: Int) -> UInt32 {
        UInt32(position * 128 + layer * 2 + value + 1)
    }

    /// Writes `positions` as decoding would, each row stamped with what it is.
    private static func fill(_ kv: KVCacheManager, _ positions: Range<Int>, layers: [Int]) {
        for position in positions {
            for layer in layers {
                for value in 0...1 {
                    _ = word(kv, layer: layer, position: position, value: value,
                             storing: stamp(layer: layer, position: position, value: value))
                }
            }
        }
        kv.advance(by: positions.count)
    }

    private static func holds(_ kv: KVCacheManager, _ positions: Range<Int>, layer: Int) -> Bool {
        positions.allSatisfy { position in
            (0...1).allSatisfy {
                word(kv, layer: layer, position: position, value: $0) == stamp(layer: layer, position: position, value: $0)
            }
        }
    }

    private static func temporaryFile() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("kv-snapshot-test-\(UUID().uuidString).kv")
    }

    /// A trimmed snapshot restores every row attention can read, into a ring
    /// of another size, and refuses each rewind that would need a row it left
    /// out.
    @Test(arguments: [0, 100]) func trimmedSnapshotGuardsTheRowsItLeavesOut(slack: Int) throws {
        let ctx = try MetalContext()
        let config = ArchConfig.gemma4_26B_A4B
        let window = config.slidingWindow, layers = [0, 5]   // sliding, full
        let kv = try KVCacheManager(device: ctx.device, config: config,
                                    maxContext: 4096, maxPrefillChunkTokens: 1024)
        // Wraps the 2,048-row ring, then drops 50 rejected rows.
        Self.fill(kv, 0..<2600, layers: layers)
        kv.rewind(to: 2550)

        let url = Self.temporaryFile()
        defer { try? FileManager.default.removeItem(at: url) }
        let out = unsafe open(url.path, O_CREAT | O_TRUNC | O_WRONLY, 0o600)
        let written = try kv.writeSnapshot(to: out, rewindSlack: slack)
        close(out)
        #expect(written.minimumPosition == 2550 - slack - 1)
        let size = try #require(try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int)
        #expect(size == written.bytes)

        let restored = try KVCacheManager(device: ctx.device, config: config,
                                          maxContext: 8192, maxPrefillChunkTokens: 2048)
        Self.fill(restored, 0..<40, layers: layers)
        let fd = unsafe open(url.path, O_RDONLY)
        defer { close(fd) }
        try restored.readSnapshot(from: fd)
        #expect(restored.position == 2550 && restored.highWaterPosition == 2550)
        #expect(Self.holds(restored, 0..<2550, layer: 5))
        #expect(Self.holds(restored, (2550 - window - slack)..<2550, layer: 0))

        // Continue, then ask for rewinds on both sides of the limit. Ring
        // slack alone (2,048 rows) would allow them all.
        Self.fill(restored, 2550..<2700, layers: layers)
        let lowest = written.minimumPosition
        #expect(restored.canRewind(to: lowest))
        #expect(!restored.canRewind(to: lowest - 1))
        #expect(2700 - (lowest - 1) <= restored.maxRewindTokens)
        // The next token at `lowest` reads the window ending there.
        #expect(Self.holds(restored, (lowest + 1 - window)..<lowest, layer: 0))

        // Snapshotting the restored cache again cannot claim rows it lacks.
        let again = Self.temporaryFile()
        defer { try? FileManager.default.removeItem(at: again) }
        let second = unsafe open(again.path, O_CREAT | O_TRUNC | O_WRONLY, 0o600)
        #expect(try restored.writeSnapshot(to: second, rewindSlack: 1024).minimumPosition == lowest)
        close(second)

        restored.reset()
        Self.fill(restored, 0..<100, layers: layers)
        #expect(restored.canRewind(to: 1))
    }

    @Test func shortSnapshotKeepsEveryRow() throws {
        let ctx = try MetalContext()
        let kv = try KVCacheManager(device: ctx.device, config: .gemma4_26B_A4B,
                                    maxContext: 2048, maxPrefillChunkTokens: 128)
        Self.fill(kv, 0..<600, layers: [0])
        let url = Self.temporaryFile()
        defer { try? FileManager.default.removeItem(at: url) }
        let out = unsafe open(url.path, O_CREAT | O_TRUNC | O_WRONLY, 0o600)
        #expect(try kv.writeSnapshot(to: out, rewindSlack: 0).minimumPosition == 0)
        close(out)
        kv.reset()
        let fd = unsafe open(url.path, O_RDONLY)
        defer { close(fd) }
        try kv.readSnapshot(from: fd)
        #expect(Self.holds(kv, 0..<600, layer: 0))
        #expect(kv.canRewind(to: 500))
    }

    @Test func rejectsTruncatedSnapshot() throws {
        let ctx = try MetalContext()
        let kv = try KVCacheManager(device: ctx.device, config: .gemma4_26B_A4B,
                                    maxContext: 256, maxPrefillChunkTokens: 64)
        let tmpURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("kv-snapshot-trunc-\(UUID().uuidString).kv")
        defer { try? FileManager.default.removeItem(at: tmpURL) }
        try Data([0x01, 0x02, 0x03]).write(to: tmpURL)

        let rfd = unsafe open(tmpURL.path, O_RDONLY)
        #expect(rfd >= 0)
        defer { close(rfd) }
        #expect(throws: KVSnapshotError.self) {
            try kv.readSnapshot(from: rfd)
        }
    }

    @Test func commonPrefixLength() {
        #expect(KVSnapshotStore.commonPrefixLength([1, 2, 3, 4], [1, 2, 9]) == 2)
        #expect(KVSnapshotStore.commonPrefixLength([], [1, 2]) == 0)
        #expect(KVSnapshotStore.commonPrefixLength([5, 6], [5, 6]) == 2)
    }
}

/// The snapshot files' life across servers, with a stand-in for the model.
@Suite struct KVSnapshotStoreTests {
    private final class Source: KVSnapshotSource {
        var value: UInt64 = 0
        let minimumPosition: Int
        private(set) var resets = 0
        init(value: UInt64 = 0, minimumPosition: Int = 0) {
            self.value = value
            self.minimumPosition = minimumPosition
        }
        func writeKVSnapshot(to fd: Int32, rewindSlack: Int) throws -> (bytes: Int, minimumPosition: Int) {
            for _ in 0..<1024 { try KVSnapshotIO.writeUInt64(fd: fd, value) }
            return (8192, minimumPosition)
        }
        func readKVSnapshot(from fd: Int32) throws {
            for _ in 0..<1024 { value = try KVSnapshotIO.readUInt64(fd: fd) }
        }
        func reset() { resets += 1 }
    }

    private final class Sandbox {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("kv-store-test-\(UUID().uuidString)", isDirectory: true)
        var directory: URL { root.appendingPathComponent("kv", isDirectory: true) }
        deinit { try? FileManager.default.removeItem(at: root) }

        func store(model: String = "m", persistent: Bool = true, maxBytes: Int = 1 << 30) -> KVSnapshotStore {
            KVSnapshotStore(storage: .init(directory: persistent ? directory : nil, maxBytes: maxBytes),
                            model: model, drafterID: nil, maxSlots: 3, maxPrefixSlots: 2, minTokens: 4,
                            temporaryDirectory: root, log: { _ in })
        }
        var files: [URL] {
            ((try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? [])
                .filter { $0.pathExtension != "" }
        }
    }

    private static let prompt: [Int32] = [9, 8, 7, 6, 5, 4]
    private static func match(_ store: KVSnapshotStore, _ prompt: [Int32] = prompt + [1],
                              maxContext: Int = 100) -> (entry: KVSnapshotStore.Entry, match: Int)? {
        store.bestMatch(for: prompt, path: "p", maxRewindTokens: 100, maxContext: maxContext)
    }

    @Test func anotherServerRestoresWhatTheLastOneSaved() throws {
        let sandbox = Sandbox()
        do {
            let first = sandbox.store()
            first.save(tokens: Self.prompt, path: "p", kind: .prefix,
                       runner: Source(value: 42, minimumPosition: 5), drafter: nil)
        }
        let mode = { (url: URL) in
            try FileManager.default.attributesOfItem(atPath: url.path)[.posixPermissions] as? Int
        }
        #expect(try mode(sandbox.directory) == 0o700)
        #expect(try mode(try #require(sandbox.files.first)) == 0o600)

        let second = sandbox.store()
        #expect(second.hasExactPrefix(tokens: Self.prompt[...], path: "p"))
        let found = try #require(Self.match(second))
        #expect(found.match == 6)
        let source = Source()
        #expect(second.restore(entry: found.entry, matchTokens: 6, runner: source, drafter: nil))
        #expect(source.value == 42 && source.resets == 0)
        // Shorter than its rows can serve, or longer than the context.
        #expect(Self.match(second, [9, 8, 7, 6, 0]) == nil)
        #expect(Self.match(second, maxContext: 5) == nil)
    }

    @Test func otherWeightsAndUnfinishedFilesAreDiscarded() throws {
        let sandbox = Sandbox()
        do { sandbox.store().save(tokens: Self.prompt, path: "p", runner: Source(), drafter: nil) }
        try Data([1]).write(to: sandbox.directory.appendingPathComponent("a.tmp"))
        try Data([1]).write(to: sandbox.directory.appendingPathComponent("b.kv"))
        #expect(sandbox.store(model: "other").entries.isEmpty)
        #expect(sandbox.files.isEmpty)
    }

    @Test func aTruncatedFileFallsBackToAColdPrefill() throws {
        let sandbox = Sandbox()
        let store = sandbox.store()
        store.save(tokens: Self.prompt, path: "p", runner: Source(value: 1), drafter: nil)
        let file = try FileHandle(forWritingTo: try #require(sandbox.files.first))
        try file.truncate(atOffset: try file.seekToEnd() - 8)
        let source = Source()
        let entry = try #require(Self.match(store)).entry
        #expect(!store.restore(entry: entry, matchTokens: 6, runner: source, drafter: nil))
        #expect(source.resets == 1 && store.entries.isEmpty && sandbox.files.isEmpty)
    }

    @Test func clearingTheDirectoryWhileRunningIsNoticed() throws {
        let sandbox = Sandbox()
        let store = sandbox.store()
        store.save(tokens: Self.prompt, path: "p", kind: .prefix, runner: Source(), drafter: nil)
        try FileManager.default.removeItem(at: sandbox.directory)
        store.dropDeletedFiles()
        #expect(!store.hasExactPrefix(tokens: Self.prompt[...], path: "p"))
        store.save(tokens: Self.prompt, path: "p", kind: .prefix, runner: Source(), drafter: nil)
        #expect(sandbox.files.count == 1)
    }

    @Test func diskBudgetDropsTheLeastRecentlyUsed() throws {
        let sandbox = Sandbox()
        let store = sandbox.store(maxBytes: 20_000)   // two 8 KiB snapshots
        for first in Int32(1)...3 {
            store.save(tokens: [first, 2, 3, 4, 5], path: "p", runner: Source(), drafter: nil)
        }
        #expect(store.entries.map { $0.tokens[0] } == [2, 3])
        #expect(sandbox.files.count == 2)
    }

    @Test func oneServerOwnsTheDirectory() throws {
        let sandbox = Sandbox()
        let first = sandbox.store()
        let second = sandbox.store()
        #expect(first.isPersistent && !second.isPersistent)
        #expect(second.directory != first.directory)
        #expect(!sandbox.store(persistent: false).isPersistent)
    }
}
