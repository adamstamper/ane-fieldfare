import Foundation
import Darwin
public import Metal

/// Per-layer FP16 K/V storage for the decode loop.
///
/// One K buffer and one V buffer per layer, allocated once in `init`; the
/// decode hot path never allocates. Sliding-window layers are rings sized to
/// the window plus one prefill chunk; full-attention layers are linear over
/// `maxContext`.
///
/// Full-attention layers share `k_proj` for K and V, but K then runs `k_norm`
/// and RoPE while V runs a no-scale `v_norm` without RoPE, so K and V always
/// need separate slots; aliasing them would overwrite V with K's rotated bytes.
///
/// `reset()` returns physical pages to the OS via `MADV_DONTNEED` so a
/// finished generation does not keep its KV resident into the next turn.
public final class KVCacheManager {
    public let maxContext: Int

    private let numLayers: Int
    private let kBuffers: [any MTLBuffer]
    private let vBuffers: [any MTLBuffer]
    private let strides: [Int]          // bytes per token, per layer
    private let isSWA: [Bool]
    private let capacityTokens: [Int]
    private let slidingWindowTokens: Int

    public private(set) var position: Int = 0
    public private(set) var highWaterPosition: Int = 0
    /// The oldest position whose sliding-window rows were ever written here.
    /// 0 after a normal prefill; a restored snapshot holds only its newest
    /// rows, and a rewind must not expose the ones before them.
    public private(set) var slidingRowsStart: Int = 0

    public init(device: any MTLDevice,
                config: ArchConfig,
                maxContext: Int,
                maxPrefillChunkTokens: Int) throws {
        precondition(maxContext > 0, "maxContext must be positive")
        precondition(maxPrefillChunkTokens > 0, "maxPrefillChunkTokens must be positive")
        guard maxContext <= config.maxPositionEmbeddings else {
            throw ModelError.contextExceedsModel(requested: maxContext,
                                                 maximum: config.maxPositionEmbeddings)
        }
        self.maxContext = maxContext
        self.numLayers = config.numLayers
        self.slidingWindowTokens = config.slidingWindow

        let fp16Size = MemoryLayout<Float16>.size
        let swaStride  = config.numKVHeads     * config.headDim     * fp16Size
        let fullStride = config.numFullKVHeads * config.fullHeadDim * fp16Size
        let swaCapacity = min(maxContext, config.slidingWindow + maxPrefillChunkTokens)

        var ks: [any MTLBuffer] = []
        var vs: [any MTLBuffer] = []
        var st: [Int] = []
        var swa: [Bool] = []
        var caps: [Int] = []
        for layer in 0..<config.numLayers {
            let isFull = config.fullAttentionLayerMask[layer] != 0
            let stride = isFull ? fullStride : swaStride
            let capacity = isFull ? maxContext : swaCapacity
            let length = capacity * stride
            guard let kBuf = device.makeBuffer(length: length, options: .storageModeShared),
                  let vBuf = device.makeBuffer(length: length, options: .storageModeShared) else {
                throw ModelError.kvAllocationFailed(layer: layer, bytes: length)
            }
            kBuf.label = "kv.K.layer\(layer)"
            vBuf.label = "kv.V.layer\(layer)"
            ks.append(kBuf)
            vs.append(vBuf)
            st.append(stride)
            swa.append(!isFull)
            caps.append(capacity)
        }
        self.kBuffers = ks
        self.vBuffers = vs
        self.strides = st
        self.isSWA = swa
        self.capacityTokens = caps
    }

    /// Physical token capacity for `layer`: the ring size for a sliding-window
    /// layer, `maxContext` for a full layer.
    public func capacity(layer: Int) -> Int { capacityTokens[layer] }

    /// The ring capacity attention maps positions with; 0 for a full layer.
    public func ringCapacity(layer: Int) -> Int {
        isSWA[layer] ? capacityTokens[layer] : 0
    }

    /// Write target for this layer's K projection at `position`.
    public func kSlot(layer: Int, position: Int) -> (buffer: any MTLBuffer, offset: Int) {
        validateRange(start: position, count: 1)
        return (kBuffers[layer], physicalSlot(layer: layer, position: position) * strides[layer])
    }

    /// Write target for this layer's V projection at `position`; never
    /// aliases `kSlot`.
    public func vSlot(layer: Int, position: Int) -> (buffer: any MTLBuffer, offset: Int) {
        validateRange(start: position, count: 1)
        return (vBuffers[layer], physicalSlot(layer: layer, position: position) * strides[layer])
    }

    public func kRange(layer: Int, start: Int, count: Int) -> (buffer: any MTLBuffer, offset: Int, stride: Int) {
        validateRange(start: start, count: count)
        validateContiguousPhysicalRange(layer: layer, start: start, count: count)
        return (kBuffers[layer], physicalSlot(layer: layer, position: start) * strides[layer], strides[layer])
    }

    public func vRange(layer: Int, start: Int, count: Int) -> (buffer: any MTLBuffer, offset: Int, stride: Int) {
        validateRange(start: start, count: count)
        validateContiguousPhysicalRange(layer: layer, start: start, count: count)
        return (vBuffers[layer], physicalSlot(layer: layer, position: start) * strides[layer], strides[layer])
    }

    func keyBuffer(layer: Int) -> any MTLBuffer { kBuffers[layer] }

    func valueBuffer(layer: Int) -> any MTLBuffer { vBuffers[layer] }

    /// Advance the position cursor once the current token's K/V are written
    /// across all layers.
    public func advance() { advance(by: 1) }

    public func advance(by count: Int) {
        precondition(count >= 0, "advance count must be non-negative")
        precondition(position + count <= maxContext, "advance would exceed maxContext")
        position += count
        highWaterPosition = max(highWaterPosition, position)
    }

    /// Maximum safe rewind before a reused SWA ring slot could become visible.
    public var maxRewindTokens: Int {
        var slack = maxContext
        for layer in 0..<numLayers where isSWA[layer] && capacityTokens[layer] < maxContext {
            slack = min(slack, max(0, capacityTokens[layer] - slidingWindowTokens))
        }
        return slack
    }

    /// Whether every row attention reads after `rewind(to: newPosition)` is
    /// still cached: the ring must not have overwritten the window, and a
    /// restored snapshot must have included it.
    public func canRewind(to newPosition: Int) -> Bool {
        newPosition >= 0 && newPosition <= position
            && highWaterPosition - newPosition <= maxRewindTokens
            && newPosition >= Self.minimumPosition(slidingRowsStart: slidingRowsStart, window: slidingWindowTokens)
    }

    /// The lowest cursor whose next token's window, `[cursor + 1 - window,
    /// cursor]`, lies within rows cached from `slidingRowsStart` on.
    private static func minimumPosition(slidingRowsStart: Int, window: Int) -> Int {
        slidingRowsStart == 0 ? 0 : slidingRowsStart + window - 1
    }

    /// Abandon the newest rows while keeping the remaining KV lineage intact.
    public func rewind(to newPosition: Int) {
        precondition(newPosition >= 0, "rewind target must be non-negative")
        precondition(newPosition <= position,
                     "rewind target \(newPosition) is beyond position \(position)")
        precondition(highWaterPosition - newPosition <= maxRewindTokens,
                     "rewind to \(newPosition) exceeds ring slack \(maxRewindTokens)")
        precondition(canRewind(to: newPosition),
                     "rewind to \(newPosition) needs sliding-window rows before \(slidingRowsStart)")
        position = newPosition
    }

    /// Drop all cached positions and return physical pages to the OS. No
    /// zeroing: attention reads only rows below the cursor.
    public func reset() {
        position = 0
        highWaterPosition = 0
        slidingRowsStart = 0
        let pageSize = Int(getpagesize())
        for buffer in kBuffers + vBuffers {
            // MTLBuffer allocations are page-aligned; never advise a partial
            // tail page.
            let length = (buffer.length / pageSize) * pageSize
            if length > 0 {
                _ = unsafe posix_madvise(buffer.contents(), length, POSIX_MADV_DONTNEED)
            }
        }
    }

    /// Writes the K/V rows needed to continue from `position`, or from up to
    /// `rewindSlack` tokens before it, to `fd`: every row of a full layer, and
    /// the newest `slidingWindow + rewindSlack` rows of a sliding-window
    /// layer. Rows are written in position order, so a cache with a different
    /// ring size can read them. Returns the bytes written and the lowest
    /// position a cache restored from them can rewind to.
    public func writeSnapshot(to fd: Int32, rewindSlack: Int) throws -> (bytes: Int, minimumPosition: Int) {
        precondition(rewindSlack >= 0, "rewindSlack must be non-negative")
        var slidingStart = max(slidingRowsStart, position - slidingWindowTokens - rewindSlack)
        for layer in 0..<numLayers where isSWA[layer] {
            // Rows this far back have been overwritten by newer ones.
            slidingStart = max(slidingStart, highWaterPosition - capacityTokens[layer])
        }
        for value in [position, slidingStart, numLayers] {
            try KVSnapshotIO.writeUInt64(fd: fd, UInt64(value))
        }
        var total = 3 * MemoryLayout<UInt64>.size
        for layer in 0..<numLayers {
            let start = isSWA[layer] ? slidingStart : 0
            try KVSnapshotIO.writeUInt64(fd: fd, UInt64(position - start))
            try KVSnapshotIO.writeUInt64(fd: fd, UInt64(strides[layer]))
            total += 2 * MemoryLayout<UInt64>.size
            for buffer in [kBuffers[layer], vBuffers[layer]] {
                for (offset, bytes) in physicalSpans(layer: layer, start: start, end: position) {
                    try unsafe KVSnapshotIO.writeBytes(fd: fd, from: buffer.contents() + offset, count: bytes)
                    total += bytes
                }
            }
        }
        return (total, Self.minimumPosition(slidingRowsStart: slidingStart, window: slidingWindowTokens))
    }

    /// Restores K/V rows and the cursor from `fd`, validating layer geometry
    /// against this cache's allocation. After a throw the contents are
    /// undefined and the caller must `reset()`.
    public func readSnapshot(from fd: Int32) throws {
        let savedPosition = try KVSnapshotIO.readCount(fd: fd)
        let savedStart = try KVSnapshotIO.readCount(fd: fd)
        let savedLayers = try KVSnapshotIO.readCount(fd: fd)
        guard savedLayers == numLayers, savedPosition <= maxContext, savedStart <= savedPosition else {
            throw KVSnapshotError.invalidHeader(
                "target KV header mismatch (pos=\(savedPosition) start=\(savedStart) layers=\(savedLayers))")
        }
        if highWaterPosition > savedPosition {
            reset()
        }
        for layer in 0..<numLayers {
            let start = isSWA[layer] ? savedStart : 0
            let rows = try KVSnapshotIO.readCount(fd: fd)
            let stride = try KVSnapshotIO.readCount(fd: fd)
            guard stride == strides[layer], rows == savedPosition - start, rows <= capacityTokens[layer] else {
                throw KVSnapshotError.invalidHeader(
                    "layer \(layer) geometry mismatch (rows=\(rows) stride=\(stride))")
            }
            for buffer in [kBuffers[layer], vBuffers[layer]] {
                for (offset, bytes) in physicalSpans(layer: layer, start: start, end: savedPosition) {
                    try unsafe KVSnapshotIO.readBytes(fd: fd, into: buffer.contents() + offset, count: bytes)
                }
            }
        }
        position = savedPosition
        highWaterPosition = savedPosition
        slidingRowsStart = savedStart
    }

    /// Byte ranges holding positions `start..<end` of `layer`, in position
    /// order: two when the ring wraps between them.
    private func physicalSpans(layer: Int, start: Int, end: Int) -> [(offset: Int, bytes: Int)] {
        let rows = end - start
        guard rows > 0 else { return [] }
        let stride = strides[layer]
        let slot = physicalSlot(layer: layer, position: start)
        let first = min(rows, capacityTokens[layer] - slot)
        return first == rows
            ? [(slot * stride, rows * stride)]
            : [(slot * stride, first * stride), (0, (rows - first) * stride)]
    }

    private func validateRange(start: Int, count: Int) {
        precondition(count >= 0, "count must be non-negative")
        precondition(start >= 0, "start must be non-negative")
        precondition(start + count <= maxContext,
                     "range \(start)..<\(start + count) exceeds maxContext \(maxContext)")
    }

    private func physicalSlot(layer: Int, position: Int) -> Int {
        position % capacityTokens[layer]
    }

    private func validateContiguousPhysicalRange(layer: Int, start: Int, count: Int) {
        guard count > 0, isSWA[layer] else { return }
        let capacity = capacityTokens[layer]
        precondition(start % capacity + count <= capacity,
                     "range \(start)..<\(start + count) wraps FP16 KV ring capacity \(capacity)")
    }
}
