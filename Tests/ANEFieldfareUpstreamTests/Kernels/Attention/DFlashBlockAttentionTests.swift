import Foundation
import Metal
import Testing
@testable import ANEFieldfareHotpath
import ANEFieldfareValidationSupport

/// The drafter's block attention against a CPU reference, across row counts,
/// key chunks (some empty), window starts and a wrapped cache ring.
@Suite struct DFlashBlockAttentionTests {
    private static let heads = 32, kvHeads = 8, dim = 128

    /// BF16 holds the top half of an FP32.
    private static func bf16(_ value: Float) -> UInt16 { UInt16(value.bitPattern >> 16) }
    private static func float(_ value: UInt16) -> Float { Float(bitPattern: UInt32(value) << 16) }

    @Test(arguments: [(0, 2, 0, 64), (5, 3, 0, 64), (300, 2, 0, 400), (300, 5, 0, 400), (301, 16, 0, 400),
                      (10, 4, 64, 96), (300, 3, 64, 96), (301, 7, 64, 96), (333, 16, 64, 96)])
    func matchesReference(_ shape: (context: Int, rows: Int, window: Int, capacity: Int)) throws {
        let (context, rows, window, capacity) = shape
        let H = Self.heads, KV = Self.kvHeads, D = Self.dim, width = (H + 2 * KV) * D
        var rng = SeedTree(0xDF1A).key("dflash-attn-\(context)-\(rows)-\(window)")
        func random(_ count: Int) -> [UInt16] { (0..<count).map { _ in Self.bf16(rng.uniform(-1, 1)) } }
        let qkv = random(rows * width), k = random(capacity * KV * D), v = random(capacity * KV * D)

        let ctx = try MetalContext()
        func buffer(_ values: [UInt16]) throws -> any MTLBuffer {
            let made = try ctx.device.newBuffer(length: values.count * 2, options: .storageModeShared)
            let to = unsafe made.contents().assumingMemoryBound(to: UInt16.self)
            for i in values.indices { unsafe to[i] = values[i] }
            return made
        }
        let chunks = DFlashDrafter.keyChunks(rows: rows), states = rows * H * chunks * 4
        let top = try ctx.device.newBuffer(length: states, options: .storageModeShared)
        let sum = try ctx.device.newBuffer(length: states, options: .storageModeShared)
        let partial = try ctx.device.newBuffer(length: states * D, options: .storageModeShared)
        let state = try ctx.device.newBuffer(length: 16, options: .storageModeShared)
        unsafe state.contents().storeBytes(of: UInt32(context), as: UInt32.self)
        let out = try buffer([UInt16](repeating: 0x7FC0, count: rows * H * D))   // NaN

        let cb = try ctx.makeCommandBuffer()
        let enc = try #require(cb.makeComputeCommandEncoder())
        enc.setComputePipelineState(try ctx.pipeline("dflash_block_attention"))
        for (i, b) in [try buffer(qkv), try buffer(k), try buffer(v), top, state].enumerated() {
            enc.setBuffer(b, offset: 0, index: i)
        }
        for (i, value) in [H, KV, rows, window == 0 ? 0 : 1, window, capacity, chunks].enumerated() {
            enc.setValue(UInt32(value), index: 5 + i)
        }
        enc.setBuffer(sum, offset: 0, index: 12)
        enc.setBuffer(partial, offset: 0, index: 13)
        enc.dispatchThreadgroups(MTLSize(width: KV, height: chunks, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32 * ((rows + 1) / 2), height: 1, depth: 1))
        enc.setComputePipelineState(try ctx.pipeline("dflash_block_attention_combine"))
        for (i, b) in [top, sum, partial, out].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
        enc.setValue(UInt32(chunks), index: 4)
        enc.dispatchThreadgroups(MTLSize(width: rows * H, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        try checkCommandBufferError(cb)

        let actual = unsafe out.contents().assumingMemoryBound(to: UInt16.self)
        var worst: Float = 0
        for r in 0..<rows {
            let position = context + r
            let first = window == 0 ? 0 : max(0, position + 1 - window)
            let end = window == 0 ? context + rows : position + 1
            for h in 0..<H {
                let kvh = h / (H / KV)
                // Offsets of the key's K and V rows, in the ring or the block.
                func dot(_ key: Int) -> Float {
                    (0..<D).reduce(Float(0)) { total, i in
                        let kv = key < context ? k[((key % capacity) * KV + kvh) * D + i]
                            : qkv[(key - context) * width + (H + kvh) * D + i]
                        return total + Self.float(qkv[r * width + h * D + i]) * Self.float(kv)
                    } / Float(D).squareRoot()
                }
                let scores = (first..<end).map(dot), peak = scores.max() ?? 0
                let weights = scores.map { exp($0 - peak) }, total = weights.reduce(0, +)
                for i in 0..<D {
                    var expected: Float = 0
                    for (weight, key) in zip(weights, first..<end) {
                        expected += weight / total * Self.float(key < context ? v[((key % capacity) * KV + kvh) * D + i]
                            : qkv[(key - context) * width + (H + KV + kvh) * D + i])
                    }
                    let value = unsafe Self.float(actual[(r * H + h) * D + i])
                    #expect(value.isFinite)
                    worst = max(worst, abs(value - expected))
                }
            }
        }
        // BF16 keeps 8 significant bits: values here are below 1.
        #expect(worst <= 0.006, "maxAbs \(worst)")
    }
}
