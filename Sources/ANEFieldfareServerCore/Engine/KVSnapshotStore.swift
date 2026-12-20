import Darwin
import Foundation
import ANEFieldfareHotpath

/// Disk-backed LRU cache of KV (+ DFlash drafter) snapshots.
///
/// `ModelEngine` holds one live KV cache in memory. When an unrelated request
/// arrives (such as a background compaction/title call or a second chat tab),
/// spilling the active KV cache to an `F_NOCACHE` temp file lets the next
/// returning turn restore it in under a second instead of re-prefilling tens
/// of thousands of tokens, without evicting memory-mapped experts from the OS
/// file cache.
final class KVSnapshotStore {
    enum Kind: String {
        case conversation
        case prefix
    }

    struct Entry {
        let id: UUID
        let url: URL
        let kind: Kind
        let tokens: [Int32]
        let path: String
        let highWaterPosition: Int
        let hasDrafter: Bool
        let byteCount: Int
        var lastUsed: UInt64
    }

    private static let fileMagic: UInt64 = 0x3130_3030_564B_4646 // "FFKV0001"
    private static let directoryPrefix = "ane-fieldfare-kv-"

    let maxSlots: Int
    let maxPrefixSlots: Int
    let minTokens: Int
    private let directory: URL
    private let log: @Sendable (String) -> Void
    private var entries: [Entry] = []
    private var clock: UInt64 = 0

    init(maxSlots: Int = KVSnapshotStore.defaultMaxSlots,
         maxPrefixSlots: Int = KVSnapshotStore.defaultMaxPrefixSlots,
         minTokens: Int = 1024,
         baseDirectory: URL = FileManager.default.temporaryDirectory,
         log: @escaping @Sendable (String) -> Void = { line in
             FileHandle.standardError.write(Data((line + "\n").utf8))
         }) {
        self.maxSlots = max(0, maxSlots)
        self.maxPrefixSlots = max(0, maxPrefixSlots)
        self.minTokens = max(1, minTokens)
        self.log = log
        let pid = ProcessInfo.processInfo.processIdentifier
        self.directory = baseDirectory.appendingPathComponent("\(Self.directoryPrefix)\(pid)", isDirectory: true)
        if self.maxSlots > 0 || self.maxPrefixSlots > 0 {
            Self.sweepStaleDirectories(in: baseDirectory)
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        }
    }

    deinit {
        try? FileManager.default.removeItem(at: directory)
    }

    static var defaultMaxSlots: Int {
        guard let raw = ProcessInfo.processInfo.environment["ANE_FIELDFARE_KV_SNAPSHOTS"],
              let parsed = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)) else {
            return 3
        }
        return max(0, parsed)
    }

    static var defaultMaxPrefixSlots: Int {
        if let raw = ProcessInfo.processInfo.environment["ANE_FIELDFARE_KV_PREFIX_SNAPSHOTS"],
           let parsed = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)) {
            return max(0, parsed)
        }
        return defaultMaxSlots == 0 ? 0 : 2
    }

    func hasExactPrefix(tokens: ArraySlice<Int32>, path: String) -> Bool {
        entries.contains { entry in
            entry.kind == .prefix && entry.path == path && entry.tokens.elementsEqual(tokens)
        }
    }

    /// Picks the snapshot (conversation or shared system prefix) with the
    /// longest reusable prefix for `promptIDs` on `path` that respects the
    /// runner's sliding-window rewind limit.
    func bestMatch(for promptIDs: [Int32], path: String, maxRewindTokens: Int) -> (entry: Entry, match: Int)? {
        guard (maxSlots > 0 || maxPrefixSlots > 0), promptIDs.count > 1 else { return nil }
        var best: (entry: Entry, match: Int)?
        for entry in entries where entry.path == path {
            let common = Self.commonPrefixLength(entry.tokens, promptIDs)
            // The prompt's last token is always prefilled for its seed.
            let reusable = min(common, promptIDs.count - 1)
            guard reusable >= minTokens,
                  reusable <= entry.tokens.count,
                  entry.highWaterPosition - reusable <= maxRewindTokens else {
                continue
            }
            if let current = best {
                if reusable > current.match {
                    best = (entry, reusable)
                }
            } else {
                best = (entry, reusable)
            }
        }
        return best
    }

    /// Spills the runner's (and optional drafter's) current KV state to disk.
    /// Conversation snapshots deduplicate by shared prefix (>= `minTokens`);
    /// prefix snapshots deduplicate by exact token sequence and keep their own
    /// LRU pool so active chats cannot evict shared system prompts.
    func save(tokens: [Int32], path: String, kind: Kind = .conversation,
              runner: RealForwardRunner, drafter: DFlashDrafter?,
              preservingID: UUID? = nil) {
        let poolLimit = kind == .prefix ? maxPrefixSlots : maxSlots
        guard poolLimit > 0, tokens.count >= minTokens else { return }
        let start = Date()
        let id = UUID()
        let tmpURL = directory.appendingPathComponent("\(id.uuidString).tmp")
        let finalURL = directory.appendingPathComponent("\(id.uuidString).kv")
        let includeDrafter = drafter != nil

        let fd = unsafe open(tmpURL.path, O_CREAT | O_TRUNC | O_WRONLY, 0o600)
        guard fd >= 0 else {
            let message = unsafe String(cString: strerror(errno))
            log("[kv-cache] save open failed: \(message)")
            return
        }
        KVSnapshotIO.disableCache(fd: fd)

        let bytesWritten: Int
        do {
            try KVSnapshotIO.writeUInt64(fd: fd, Self.fileMagic)
            try KVSnapshotIO.writeUInt64(fd: fd, includeDrafter ? 1 : 0)
            var total = 2 * MemoryLayout<UInt64>.size
            total += try runner.writeKVSnapshot(to: fd)
            if let drafter {
                total += try drafter.writeSnapshot(to: fd)
            }
            close(fd)
            try FileManager.default.moveItem(at: tmpURL, to: finalURL)
            bytesWritten = total
        } catch {
            close(fd)
            try? FileManager.default.removeItem(at: tmpURL)
            log("[kv-cache] save failed: \(error)")
            return
        }

        // Deduplicate within the same pool (never evict a prefix snapshot when
        // saving a conversation snapshot, or vice versa).
        entries.removeAll { existing in
            guard existing.id != preservingID,
                  existing.kind == kind,
                  existing.path == path else {
                return false
            }
            let sameTarget: Bool
            switch kind {
            case .prefix:
                sameTarget = existing.tokens == tokens
            case .conversation:
                sameTarget = Self.commonPrefixLength(existing.tokens, tokens) >= minTokens
            }
            guard sameTarget else { return false }
            try? FileManager.default.removeItem(at: existing.url)
            return true
        }

        // Evict LRU entries within this pool if at capacity, never evicting `preservingID`.
        while entries.count(where: { $0.kind == kind }) >= poolLimit {
            guard let victimIndex = entries.indices
                .filter({ entries[$0].kind == kind && entries[$0].id != preservingID })
                .min(by: { entries[$0].lastUsed < entries[$1].lastUsed }) else {
                break
            }
            let victim = entries.remove(at: victimIndex)
            try? FileManager.default.removeItem(at: victim.url)
        }

        clock += 1
        entries.append(Entry(
            id: id,
            url: finalURL,
            kind: kind,
            tokens: tokens,
            path: path,
            highWaterPosition: runner.kvHighWaterPosition,
            hasDrafter: includeDrafter,
            byteCount: bytesWritten,
            lastUsed: clock))

        let poolCount = entries.count(where: { $0.kind == kind })
        let label = kind == .prefix ? "prefix " : ""
        let elapsed = Date().timeIntervalSince(start)
        log("[kv-cache] saved \(label)\(tokens.count)tok (\(Self.formatMiB(bytesWritten))) in \(Self.formatSeconds(elapsed)) [\(kind.rawValue)=\(poolCount)/\(poolLimit)]")
    }

    /// Restores a previously saved snapshot into `runner` and optional `drafter`.
    /// Returns `false` (and drops the entry) if the file cannot be read cleanly.
    func restore(entry: Entry, matchTokens: Int, runner: RealForwardRunner, drafter: DFlashDrafter?) -> Bool {
        let start = Date()
        let fd = unsafe open(entry.url.path, O_RDONLY)
        guard fd >= 0 else {
            drop(id: entry.id)
            return false
        }
        KVSnapshotIO.disableCache(fd: fd)
        defer { close(fd) }

        do {
            let magic = try KVSnapshotIO.readUInt64(fd: fd)
            guard magic == Self.fileMagic else {
                throw KVSnapshotError.invalidHeader("bad magic")
            }
            let hasDrafterFlag = try KVSnapshotIO.readUInt64(fd: fd) != 0
            guard hasDrafterFlag == entry.hasDrafter,
                  !hasDrafterFlag || drafter != nil else {
                throw KVSnapshotError.invalidHeader("drafter availability mismatch")
            }
            try runner.readKVSnapshot(from: fd)
            if hasDrafterFlag, let drafter {
                try drafter.readSnapshot(from: fd)
            }
        } catch {
            log("[kv-cache] restore failed, falling back to cold prefill: \(error)")
            runner.reset()
            drafter?.reset()
            drop(id: entry.id)
            return false
        }

        clock += 1
        if let idx = entries.firstIndex(where: { $0.id == entry.id }) {
            entries[idx].lastUsed = clock
        }
        let label = entry.kind == .prefix ? "prefix " : ""
        let elapsed = Date().timeIntervalSince(start)
        log("[kv-cache] restored \(label)\(entry.tokens.count)tok (match \(matchTokens)tok, \(Self.formatMiB(entry.byteCount))) in \(Self.formatSeconds(elapsed))")
        return true
    }

    private func drop(id: UUID) {
        if let idx = entries.firstIndex(where: { $0.id == id }) {
            let removed = entries.remove(at: idx)
            try? FileManager.default.removeItem(at: removed.url)
        }
    }

    static func commonPrefixLength(_ lhs: [Int32], _ rhs: [Int32]) -> Int {
        let limit = min(lhs.count, rhs.count)
        var i = 0
        while i < limit && lhs[i] == rhs[i] { i += 1 }
        return i
    }

    private static func sweepStaleDirectories(in baseDirectory: URL) {
        guard let items = try? FileManager.default.contentsOfDirectory(
            at: baseDirectory, includingPropertiesForKeys: nil) else {
            return
        }
        let myPID = ProcessInfo.processInfo.processIdentifier
        for item in items {
            let name = item.lastPathComponent
            guard name.hasPrefix(directoryPrefix),
                  let pid = Int32(name.dropFirst(directoryPrefix.count)),
                  pid != myPID else {
                continue
            }
            if kill(pid, 0) != 0 && errno == ESRCH {
                try? FileManager.default.removeItem(at: item)
            }
        }
    }

    private static func formatMiB(_ bytes: Int) -> String {
        let tenths = (bytes * 10 + (1024 * 1024) / 2) / (1024 * 1024)
        return "\(tenths / 10).\(tenths % 10) MiB"
    }

    private static func formatSeconds(_ seconds: Double) -> String {
        let hundredths = max(0, Int((seconds * 100).rounded()))
        let whole = hundredths / 100
        let frac = hundredths % 100
        let fracStr = frac < 10 ? "0\(frac)" : "\(frac)"
        return "\(whole).\(fracStr)s"
    }
}
