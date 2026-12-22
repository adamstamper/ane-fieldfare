import Darwin
import Foundation

public enum KVSnapshotError: Error, CustomStringConvertible {
    case ioFailed(operation: String, code: Int32)
    case unexpectedEOF
    case invalidHeader(String)
    case blitUnavailable

    public var description: String {
        switch self {
        case .ioFailed(let op, let code):
            let message = unsafe String(cString: strerror(code))
            return "KV snapshot \(op) failed (errno \(code): \(message))"
        case .unexpectedEOF:
            return "KV snapshot ended unexpectedly"
        case .invalidHeader(let detail):
            return "invalid KV snapshot: \(detail)"
        case .blitUnavailable:
            return "Metal blit encoder unavailable"
        }
    }
}

/// Chunked POSIX file I/O for KV snapshots. Calls `F_NOCACHE` on the descriptor
/// so spilling and restoring gigabyte snapshots never evicts memory-mapped
/// expert weights from the OS file cache.
public enum KVSnapshotIO {
    private static let chunkBytes = 64 * 1024 * 1024

    public static func disableCache(fd: Int32) {
        _ = fcntl(fd, F_NOCACHE, 1)
    }

    public static func writeBytes(fd: Int32, from pointer: UnsafeRawPointer, count: Int) throws {
        var offset = 0
        while offset < count {
            let step = min(chunkBytes, count - offset)
            let written = unsafe Darwin.write(fd, pointer.advanced(by: offset), step)
            if written < 0 {
                if errno == EINTR { continue }
                throw KVSnapshotError.ioFailed(operation: "write", code: errno)
            }
            if written == 0 {
                throw KVSnapshotError.ioFailed(operation: "write", code: EIO)
            }
            offset += written
        }
    }

    public static func readBytes(fd: Int32, into pointer: UnsafeMutableRawPointer, count: Int) throws {
        var offset = 0
        while offset < count {
            let step = min(chunkBytes, count - offset)
            let got = unsafe Darwin.read(fd, pointer.advanced(by: offset), step)
            if got < 0 {
                if errno == EINTR { continue }
                throw KVSnapshotError.ioFailed(operation: "read", code: errno)
            }
            if got == 0 {
                throw KVSnapshotError.unexpectedEOF
            }
            offset += got
        }
    }

    public static func writeUInt64(fd: Int32, _ value: UInt64) throws {
        var le = value.littleEndian
        try withUnsafeBytes(of: &le) { raw in
            guard let base = raw.baseAddress else { return }
            try unsafe writeBytes(fd: fd, from: base, count: MemoryLayout<UInt64>.size)
        }
    }

    public static func readUInt64(fd: Int32) throws -> UInt64 {
        var le: UInt64 = 0
        try withUnsafeMutableBytes(of: &le) { raw in
            guard let base = raw.baseAddress else { return }
            try unsafe readBytes(fd: fd, into: base, count: MemoryLayout<UInt64>.size)
        }
        return UInt64(littleEndian: le)
    }

    /// A `UInt64` that must fit a non-negative `Int`, as every count does.
    public static func readCount(fd: Int32) throws -> Int {
        let value = try readUInt64(fd: fd)
        guard let count = Int(exactly: value) else {
            throw KVSnapshotError.invalidHeader("count \(value) out of range")
        }
        return count
    }
}
