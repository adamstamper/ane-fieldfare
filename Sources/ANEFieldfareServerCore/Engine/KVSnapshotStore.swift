import CryptoKit
import Darwin
public import Foundation
import ANEFieldfareHotpath

/// Where KV snapshots live and how much disk they may take.
public struct KVSnapshotStorage: Sendable, Equatable {
    /// Kept across server runs; nil keeps snapshots in a temporary directory
    /// for the life of the process only.
    public var directory: URL?
    /// Least recently used snapshots go first once the files exceed this.
    public var maxBytes: Int

    public init(directory: URL? = KVSnapshotStorage.defaultDirectory, maxBytes: Int = 8 << 30) {
        self.directory = directory
        self.maxBytes = maxBytes
    }

    /// `~/Library/Caches/ane-fieldfare/kv`, which backups skip.
    public static var defaultDirectory: URL {
        URL.cachesDirectory.appending(path: "ane-fieldfare/kv", directoryHint: .isDirectory)
    }
}

/// What the store saves and restores: the target model's KV cache.
protocol KVSnapshotSource: AnyObject {
    func writeKVSnapshot(to fd: Int32, rewindSlack: Int) throws -> (bytes: Int, minimumPosition: Int)
    func readKVSnapshot(from fd: Int32) throws
    func reset()
}

extension RealForwardRunner: KVSnapshotSource {}

/// Disk-backed LRU cache of KV (+ DFlash drafter) snapshots.
///
/// `ModelEngine` holds one live KV cache in memory. When an unrelated request
/// arrives (such as a background compaction/title call or a second chat tab),
/// spilling the active KV cache to an `F_NOCACHE` file lets the next
/// returning turn restore it in under a second instead of re-prefilling tens
/// of thousands of tokens, without evicting memory-mapped experts from the OS
/// file cache.
///
/// With a storage directory the files outlive the process: each carries its
/// own description, and the next server with the same model picks them up.
/// They hold the prompts' tokens, so only their owner can read them. One
/// process uses the directory at a time; another falls back to a temporary
/// one. The files may be deleted at any moment, even while the server runs.
final class KVSnapshotStore {
    enum Kind: String, Codable {
        case conversation
        case prefix

        /// How far before its end a restored snapshot can still be rewound.
        /// A returning chat may differ in its last few tokens; a shared
        /// prefix is only ever continued from its end.
        var rewindSlack: Int {
            switch self {
            case .conversation: 1024
            case .prefix: 0
            }
        }
    }

    /// What a snapshot file says about itself, ahead of its KV rows.
    struct Description: Codable {
        let kind: Kind
        let path: String
        let tokens: [Int32]
        let model: String
        /// The drafter whose context rows follow the model's; nil without.
        let drafter: String?
    }

    struct Entry {
        let id: UUID
        let url: URL
        let kind: Kind
        let tokens: [Int32]
        let path: String
        /// The shortest prefix the file's sliding-window rows can serve.
        let minimumReuse: Int
        let hasDrafter: Bool
        let byteCount: Int
        var lastUsed: UInt64
    }

    /// Changes whenever the layout does; other versions are discarded.
    private static let fileMagic: UInt64 = 0x3230_3030_564B_4646 // "FFKV0002"
    private static let endMagic: UInt64 = 0x444E_4530_564B_4646 // "FFKV0END"
    private static let maxDescriptionBytes = 64 << 20
    private static let directoryPrefix = "ane-fieldfare-kv-"

    let maxSlots: Int
    let maxPrefixSlots: Int
    let minTokens: Int
    let maxBytes: Int
    /// Whether the files outlive this process.
    let isPersistent: Bool
    let directory: URL
    private let model: String
    private let drafterID: String?
    /// Held open, and locked, for as long as this store owns `directory`.
    private let lockFD: Int32
    private let log: @Sendable (String) -> Void
    private(set) var entries: [Entry] = []
    private var clock: UInt64 = 0

    /// `model` and `drafterID` identify the weights (`identity(...)`):
    /// snapshots written with others are deleted.
    init(storage: KVSnapshotStorage, model: String, drafterID: String?,
         maxSlots: Int = KVSnapshotStore.defaultMaxSlots,
         maxPrefixSlots: Int = KVSnapshotStore.defaultMaxPrefixSlots,
         minTokens: Int = 1024,
         temporaryDirectory: URL = FileManager.default.temporaryDirectory,
         log: @escaping @Sendable (String) -> Void = { line in
             FileHandle.standardError.write(Data((line + "\n").utf8))
         }) {
        self.maxSlots = max(0, maxSlots)
        self.maxPrefixSlots = max(0, maxPrefixSlots)
        self.minTokens = max(1, minTokens)
        self.maxBytes = storage.maxBytes
        self.model = model
        self.drafterID = drafterID
        self.log = log
        let enabled = self.maxSlots > 0 || self.maxPrefixSlots > 0
        var lock: Int32 = -1
        if enabled, let wanted = storage.directory {
            lock = Self.claim(wanted)
            if lock < 0 {
                log("[kv-cache] \(wanted.path) is unavailable or in use by another server; "
                    + "keeping snapshots for this run only")
            }
        }
        lockFD = lock
        isPersistent = lock >= 0
        if lock >= 0, let wanted = storage.directory {
            directory = wanted
            loadEntries()
        } else {
            let pid = ProcessInfo.processInfo.processIdentifier
            directory = temporaryDirectory.appendingPathComponent("\(Self.directoryPrefix)\(pid)", isDirectory: true)
            if enabled {
                Self.sweepStaleDirectories(in: temporaryDirectory)
                try? Self.makePrivateDirectory(directory)
            }
        }
    }

    deinit {
        if isPersistent {
            close(lockFD)
        } else {
            try? FileManager.default.removeItem(at: directory)
        }
    }

    /// A digest naming a set of weights: `manifest`'s bytes, which hash or
    /// configure them, and the size of each of `files`.
    static func identity(manifest: URL, files: [URL] = []) throws -> String {
        var hash = SHA256()
        hash.update(data: try Data(contentsOf: manifest))
        for file in files {
            let size = try FileManager.default.attributesOfItem(atPath: file.path)[.size] as? Int ?? 0
            hash.update(data: Data("\(file.lastPathComponent)=\(size);".utf8))
        }
        return hash.finalize().map { byte in
            let hex = String(byte, radix: 16)
            return hex.count == 1 ? "0" + hex : hex
        }.joined()
    }

    private static func makePrivateDirectory(_ url: URL) throws {
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
    }

    /// Creates and locks `directory`. Returns the lock's descriptor, or -1.
    private static func claim(_ directory: URL) -> Int32 {
        guard (try? makePrivateDirectory(directory)) != nil else { return -1 }
        let fd = unsafe open(directory.appendingPathComponent("lock").path,
                             O_CREAT | O_RDWR | O_CLOEXEC, 0o600)
        guard fd >= 0 else { return -1 }
        guard flock(fd, LOCK_EX | LOCK_NB) == 0 else {
            close(fd)
            return -1
        }
        return fd
    }

    /// Picks up the snapshots an earlier server left, oldest first, and
    /// deletes unfinished ones and those this server cannot use.
    private func loadEntries() {
        let keys: Set<URLResourceKey> = [.contentModificationDateKey, .fileSizeKey]
        let files = (try? FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: Array(keys))) ?? []
        var found: [(url: URL, used: Date, bytes: Int)] = []
        for url in files {
            switch url.pathExtension {
            case "tmp": try? FileManager.default.removeItem(at: url)
            case "kv":
                let values = try? url.resourceValues(forKeys: keys)
                found.append((url, values?.contentModificationDate ?? .distantPast, values?.fileSize ?? 0))
            default: break
            }
        }
        for (url, _, bytes) in found.sorted(by: { $0.used < $1.used }) {
            guard let (description, minimumReuse) = try? Self.describe(url),
                  description.model == model,
                  description.drafter == nil || drafterID == nil || description.drafter == drafterID else {
                try? FileManager.default.removeItem(at: url)
                continue
            }
            clock += 1
            entries.append(Entry(id: UUID(), url: url, kind: description.kind, tokens: description.tokens,
                                 path: description.path, minimumReuse: minimumReuse,
                                 hasDrafter: description.drafter != nil, byteCount: bytes, lastUsed: clock))
        }
        for kind in [Kind.conversation, .prefix] { evict(kind, to: poolLimit(kind)) }
        evictToBudget()
        if !entries.isEmpty {
            log("[kv-cache] \(entries.count) snapshot(s) from earlier runs "
                + "(\(Self.formatMiB(entries.reduce(0) { $0 + $1.byteCount }))) in \(directory.path)")
        }
    }

    private static func describe(_ url: URL) throws -> (Description, minimumReuse: Int) {
        let fd = unsafe open(url.path, O_RDONLY)
        guard fd >= 0 else { throw KVSnapshotError.ioFailed(operation: "open", code: errno) }
        defer { close(fd) }
        return try readHeader(fd)
    }

    /// Reads everything ahead of the KV rows.
    private static func readHeader(_ fd: Int32) throws -> (Description, minimumReuse: Int) {
        guard try KVSnapshotIO.readUInt64(fd: fd) == fileMagic else {
            throw KVSnapshotError.invalidHeader("bad magic")
        }
        let minimumReuse = try KVSnapshotIO.readCount(fd: fd)
        let count = try KVSnapshotIO.readCount(fd: fd)
        guard count <= maxDescriptionBytes else { throw KVSnapshotError.invalidHeader("description of \(count) bytes") }
        var data = Data(count: count)
        try unsafe data.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            try unsafe KVSnapshotIO.readBytes(fd: fd, into: base, count: count)
        }
        return (try JSONDecoder().decode(Description.self, from: data), minimumReuse)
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

    private func poolLimit(_ kind: Kind) -> Int { kind == .prefix ? maxPrefixSlots : maxSlots }

    /// Forgets snapshots whose files are gone. The menu bar plugin, or anyone,
    /// may clear the directory while the server runs.
    func dropDeletedFiles() {
        let before = entries.count
        entries.removeAll { !FileManager.default.fileExists(atPath: $0.url.path) }
        if entries.count < before {
            log("[kv-cache] \(before - entries.count) snapshot(s) were deleted from disk")
        }
    }

    func hasExactPrefix(tokens: ArraySlice<Int32>, path: String) -> Bool {
        entries.contains { entry in
            entry.kind == .prefix && entry.path == path && entry.tokens.elementsEqual(tokens)
        }
    }

    /// Picks the snapshot (conversation or shared system prefix) with the
    /// longest reusable prefix for `promptIDs` on `path` that respects the
    /// runner's sliding-window rewind limit and fits its `maxContext`.
    func bestMatch(for promptIDs: [Int32], path: String, maxRewindTokens: Int,
                   maxContext: Int) -> (entry: Entry, match: Int)? {
        guard (maxSlots > 0 || maxPrefixSlots > 0), promptIDs.count > 1 else { return nil }
        var best: (entry: Entry, match: Int)?
        for entry in entries where entry.path == path && entry.tokens.count <= maxContext {
            let common = Self.commonPrefixLength(entry.tokens, promptIDs)
            // The prompt's last token is always prefilled for its seed.
            let reusable = min(common, promptIDs.count - 1)
            guard reusable >= minTokens,
                  reusable >= entry.minimumReuse,
                  entry.tokens.count - reusable <= maxRewindTokens else {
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
              runner: any KVSnapshotSource, drafter: DFlashDrafter?,
              preservingID: UUID? = nil) {
        let poolLimit = poolLimit(kind)
        guard poolLimit > 0, tokens.count >= minTokens else { return }
        let start = Date()
        let id = UUID()
        let tmpURL = directory.appendingPathComponent("\(id.uuidString).tmp")
        let finalURL = directory.appendingPathComponent("\(id.uuidString).kv")
        let description = Description(kind: kind, path: path, tokens: tokens, model: model,
                                      drafter: drafter == nil ? nil : drafterID)

        // The directory itself may have been deleted since the last save.
        try? Self.makePrivateDirectory(directory)
        let fd = unsafe open(tmpURL.path, O_CREAT | O_TRUNC | O_WRONLY, 0o600)
        guard fd >= 0 else {
            let message = unsafe String(cString: strerror(errno))
            log("[kv-cache] save open failed: \(message)")
            return
        }
        KVSnapshotIO.disableCache(fd: fd)

        let bytesWritten: Int, minimumReuse: Int
        do {
            let header = try JSONEncoder().encode(description)
            try KVSnapshotIO.writeUInt64(fd: fd, Self.fileMagic)
            // The rows decide this; it is filled in after them.
            try KVSnapshotIO.writeUInt64(fd: fd, 0)
            try KVSnapshotIO.writeUInt64(fd: fd, UInt64(header.count))
            try unsafe header.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                try unsafe KVSnapshotIO.writeBytes(fd: fd, from: base, count: header.count)
            }
            let rows = try runner.writeKVSnapshot(to: fd, rewindSlack: kind.rewindSlack)
            minimumReuse = rows.minimumPosition
            _ = try drafter?.writeSnapshot(to: fd)
            try KVSnapshotIO.writeUInt64(fd: fd, Self.endMagic)
            bytesWritten = Int(lseek(fd, 0, SEEK_CUR))
            guard lseek(fd, off_t(MemoryLayout<UInt64>.size), SEEK_SET) >= 0 else {
                throw KVSnapshotError.ioFailed(operation: "seek", code: errno)
            }
            try KVSnapshotIO.writeUInt64(fd: fd, UInt64(minimumReuse))
            close(fd)
            try FileManager.default.moveItem(at: tmpURL, to: finalURL)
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

        evict(kind, to: poolLimit - 1, preserving: preservingID)

        clock += 1
        entries.append(Entry(
            id: id,
            url: finalURL,
            kind: kind,
            tokens: tokens,
            path: path,
            minimumReuse: minimumReuse,
            hasDrafter: drafter != nil,
            byteCount: bytesWritten,
            lastUsed: clock))
        evictToBudget(preserving: preservingID)

        let poolCount = entries.count(where: { $0.kind == kind })
        let label = kind == .prefix ? "prefix " : ""
        let elapsed = Date().timeIntervalSince(start)
        log("[kv-cache] saved \(label)\(tokens.count)tok (\(Self.formatMiB(bytesWritten))) in \(Self.formatSeconds(elapsed)) [\(kind.rawValue)=\(poolCount)/\(poolLimit)]")
    }

    /// Deletes this pool's least recently used snapshots until at most
    /// `limit` are left, never `preserving`.
    private func evict(_ kind: Kind, to limit: Int, preserving: UUID? = nil) {
        while entries.count(where: { $0.kind == kind }) > limit,
              let victim = leastRecentlyUsed(where: { $0.kind == kind && $0.id != preserving }) {
            drop(id: victim)
        }
    }

    /// Deletes least recently used snapshots until the rest fit `maxBytes`.
    private func evictToBudget(preserving: UUID? = nil) {
        while entries.reduce(0, { $0 + $1.byteCount }) > maxBytes,
              let victim = leastRecentlyUsed(where: { $0.id != preserving }) {
            drop(id: victim)
            log("[kv-cache] deleted a snapshot to stay within \(Self.formatMiB(maxBytes))")
        }
    }

    private func leastRecentlyUsed(where eligible: (Entry) -> Bool) -> UUID? {
        entries.filter(eligible).min { $0.lastUsed < $1.lastUsed }?.id
    }

    /// Restores a previously saved snapshot into `runner` and optional `drafter`.
    /// Returns `false` (and drops the entry) if the file cannot be read cleanly.
    func restore(entry: Entry, matchTokens: Int, runner: any KVSnapshotSource, drafter: DFlashDrafter?) -> Bool {
        let start = Date()
        let fd = unsafe open(entry.url.path, O_RDONLY)
        guard fd >= 0 else {
            drop(id: entry.id)
            return false
        }
        KVSnapshotIO.disableCache(fd: fd)
        defer { close(fd) }

        do {
            _ = try Self.readHeader(fd)
            guard !entry.hasDrafter || drafter != nil else {
                throw KVSnapshotError.invalidHeader("drafter availability mismatch")
            }
            try runner.readKVSnapshot(from: fd)
            if entry.hasDrafter, let drafter {
                try drafter.readSnapshot(from: fd)
            }
            guard try KVSnapshotIO.readUInt64(fd: fd) == Self.endMagic else {
                throw KVSnapshotError.invalidHeader("bad end marker")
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
        // The next server orders the files by modification time.
        try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: entry.url.path)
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
