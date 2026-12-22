import Foundation
import Metal

enum PrefillAttentionLayerKind: Sendable, Equatable {
    case full
    case slidingWindow
}

/// Mirrored field for field by `PrefillAttentionParams` in prefill.metal.
struct PrefillAttentionParams: Sendable, Equatable {
    var startPosition: UInt32
    var queryCount: UInt32
    var headDim: UInt32
    var numQHeads: UInt32
    var numKVHeads: UInt32
    var kvValidCount: UInt32
    var slidingWindow: UInt32
    var kvTokenStrideElements: UInt32
    var qTokenStrideElements: UInt32
    var oTokenStrideElements: UInt32
    var scale: Float
    var bidirectionalBlockStart: UInt32
    var bidirectionalBlockEnd: UInt32
}

final class PrefillAttention {
    private let context: MetalContext
    private let psoCausalTiled: any MTLComputePipelineState
    /// Apple9 (M3, M4) runs the full layers on the SIMD-group matrix kernel:
    /// it has no tensor units behind matmul2d, as Apple10 does. Earlier GPUs
    /// are unmeasured and keep the tensor kernel.
    private let prefersSIMDMatrices: Bool
    /// One softmax state per (query, head, key chunk) between the passes of a
    /// split dispatch: its maximum, its weight sum, its weighted values.
    /// Layers run in order on one queue, so they share it.
    private let chunkMax, chunkSum, chunkOut: any MTLBuffer
    /// Queries times key chunks a split dispatch may use.
    private static let maxSplitStates = 64

    init(context: MetalContext) throws {
        self.context = context
        self.prefersSIMDMatrices = context.device.supportsFamily(.apple9) && !context.device.supportsFamily(.apple10)
        self.psoCausalTiled = try context.pipeline("attention_prefill_causal_tiled")
        let states = Self.maxSplitStates * 16 * MemoryLayout<Float>.stride
        chunkMax = try context.device.newBuffer(length: states, options: .storageModePrivate)
        chunkSum = try context.device.newBuffer(length: states, options: .storageModePrivate)
        chunkOut = try context.device.newBuffer(length: states * 512, options: .storageModePrivate)
    }

    /// Gemma's shapes without a bidirectional block run the grouped-query
    /// tensor kernel, or on Apple9 its SIMD-group matrix counterpart for the
    /// full layers; other head sizes 256 and 512 the SIMD kernel, and the
    /// rest the tiled kernel. `keyChunks` overrides `keyChunkCount` and
    /// `simdMatrices` the choice between those two, for tests.
    func encodeCausal(commandBuffer: any MTLCommandBuffer,
                      q: any MTLBuffer,
                      k: any MTLBuffer,
                      v: any MTLBuffer,
                      out: any MTLBuffer,
                      params: PrefillAttentionParams,
                      kvRingCapacity: UInt32,
                      layerKind: PrefillAttentionLayerKind,
                      keyChunks: Int? = nil,
                      simdMatrices: Bool? = nil) throws {
        let params = Self.effective(params, layerKind: layerKind)
        // Up to 8 rows, the tensor kernel splits the keys to fill the GPU.
        if simdMatrices ?? (prefersSIMDMatrices && params.queryCount > 8),
           kvRingCapacity == 0, Self.fitsSIMDMatrices(params) {
            try dispatch(commandBuffer, try context.pipeline("attention_prefill_gqa_simd_d512"),
                         q: q, k: k, v: v, out: out, params: params, threads: 256, headsPerGroup: 8,
                         queryGroups: (Int(params.queryCount) + 1) / 2)
            return
        }
        if let shape = Self.gqaTensorShape(params) {
            var constants = kvRingCapacity > 0
                ? [MetalFunctionConstant(index: 76, value: .uint32(kvRingCapacity))] : []
            let chunks = keyChunks ?? Self.keyChunkCount(params)
            if chunks > 1 {
                constants.append(MetalFunctionConstant(index: 78, value: .uint32(UInt32(chunks))))
                try encodeSplit(commandBuffer, try context.pipeline(shape.name, constants: constants),
                                q: q, k: k, v: v, out: out, params: params, shape: shape, chunks: chunks)
                return
            }
            let pipeline = try context.pipeline(shape.name, constants: constants)
            let queries = 16 / shape.heads
            try dispatch(commandBuffer, pipeline, q: q, k: k, v: v, out: out, params: params,
                         threads: shape.threads, headsPerGroup: shape.heads,
                         queryGroups: (Int(params.queryCount) + queries - 1) / queries)
            return
        }
        if [256, 512].contains(params.headDim) {
            let pipeline = try context.pipeline("attention_prefill_causal_simd",
                constants: [MetalFunctionConstant(index: 76, value: .uint32(kvRingCapacity)),
                            MetalFunctionConstant(index: 77, value: .uint32(params.headDim))])
            try dispatch(commandBuffer, pipeline, q: q, k: k, v: v, out: out, params: params,
                         threads: 32, headsPerGroup: 1)
        } else {
            try encodeCausalTiled(commandBuffer: commandBuffer, q: q, k: k, v: v, out: out, params: params,
                                  kvRingCapacity: kvRingCapacity, layerKind: layerKind)
        }
    }

    /// The grouped-query tensor kernel for this shape: head size 256 with two
    /// query heads a KV head, or 512 with eight; none with a bidirectional
    /// block.
    private static func gqaTensorShape(_ p: PrefillAttentionParams) -> (name: String, heads: Int, threads: Int)? {
        guard p.bidirectionalBlockStart == p.bidirectionalBlockEnd else { return nil }
        switch (p.headDim, p.numQHeads / p.numKVHeads) {
        case (256, 2): return ("attention_prefill_gqa_tensorops_d256_h2", 2, 128)
        case (512, 8): return ("attention_prefill_gqa_tensorops_d512_h8", 8, 256)
        default: return nil
        }
    }

    /// The shape `attention_prefill_gqa_simd_d512` takes: Gemma's full layers,
    /// whose window, as the runner passes it, spans every key.
    static func fitsSIMDMatrices(_ p: PrefillAttentionParams) -> Bool {
        p.headDim == 512 && p.numQHeads == 8 * p.numKVHeads
            && (p.slidingWindow == 0 || p.slidingWindow >= p.kvValidCount)
            && p.bidirectionalBlockStart == p.bidirectionalBlockEnd
    }

    /// How many chunks to cut the keys into: enough for a small block's
    /// threadgroups to fill the GPU, 1 when the queries do that themselves.
    /// Best or within noise of it on a 10-core M4 from 512 to 64,000 keys.
    static func keyChunkCount(_ p: PrefillAttentionParams) -> Int {
        // The merge writes rows without padding.
        guard p.oTokenStrideElements == p.numQHeads * p.headDim else { return 1 }
        return switch p.queryCount {
        case ...2: 8
        case ...8: 4
        default: 1
        }
    }

    /// The grouped-query kernel over `chunks` key chunks, then the merge.
    private func encodeSplit(_ commandBuffer: any MTLCommandBuffer, _ pipeline: any MTLComputePipelineState,
                             q: any MTLBuffer, k: any MTLBuffer, v: any MTLBuffer, out: any MTLBuffer,
                             params: PrefillAttentionParams, shape: (name: String, heads: Int, threads: Int),
                             chunks: Int) throws {
        let queries = Int(params.queryCount), heads = Int(params.numQHeads)
        precondition(queries * chunks <= Self.maxSplitStates && heads <= 16, "split attention scratch is too small")
        precondition(params.oTokenStrideElements == params.numQHeads * params.headDim,
                     "split attention writes contiguous rows")
        precondition(shape.threads <= pipeline.maxTotalThreadsPerThreadgroup,
                     "prefill attention needs \(shape.threads) threads per threadgroup")
        let partial = try commandBuffer.makeTracedComputeEncoder()
        partial.setComputePipelineState(pipeline)
        for (i, buffer) in [q, k, v, out].enumerated() { partial.setBuffer(buffer, offset: 0, index: i) }
        partial.setValue(params, index: 4)
        for (i, buffer) in [chunkMax, chunkSum, chunkOut].enumerated() { partial.setBuffer(buffer, offset: 0, index: 5 + i) }
        let perGroup = 16 / shape.heads
        partial.dispatchThreadgroups(
            MTLSize(width: (queries + perGroup - 1) / perGroup, height: heads / shape.heads, depth: chunks),
            threadsPerThreadgroup: MTLSize(width: shape.threads, height: 1, depth: 1))
        partial.endEncoding()

        // The decode merge takes one row of heads; a block is just more heads.
        let combine = try commandBuffer.makeTracedComputeEncoder()
        combine.setComputePipelineState(try context.pipeline("attention_decode_combine", constants: [
            MetalFunctionConstant(index: 60, value: .uint32(params.headDim)),
            MetalFunctionConstant(index: 65, value: .uint32(UInt32(chunks))),
        ]))
        for (i, buffer) in [chunkMax, chunkSum, chunkOut, out].enumerated() { combine.setBuffer(buffer, offset: 0, index: i) }
        combine.setValue(params.headDim, index: 4)
        combine.setValue(UInt32(chunks), index: 5)
        combine.dispatchThreadgroups(MTLSize(width: queries * heads, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        combine.endEncoding()
    }

    /// The tiled kernel, for any head size; the reference the others match.
    func encodeCausalTiled(commandBuffer: any MTLCommandBuffer,
                           q: any MTLBuffer,
                           k: any MTLBuffer,
                           v: any MTLBuffer,
                           out: any MTLBuffer,
                           params: PrefillAttentionParams,
                           kvRingCapacity: UInt32,
                           layerKind: PrefillAttentionLayerKind) throws {
        let params = Self.effective(params, layerKind: layerKind)
        let pipeline = kvRingCapacity > 0
            ? try context.pipeline("attention_prefill_causal_tiled",
                                   constants: [MetalFunctionConstant(index: 76, value: .uint32(kvRingCapacity))])
            : psoCausalTiled
        let threadWidth = max(1, pipeline.threadExecutionWidth)
        try dispatch(commandBuffer, pipeline, q: q, k: k, v: v, out: out, params: params,
                     threads: roundUp(max(threadWidth, Int(params.headDim)), toMultipleOf: threadWidth),
                     headsPerGroup: 1)
    }

    /// `params` validated, with the image block dropped on full-attention
    /// layers: only sliding-window layers make it bidirectional.
    private static func effective(_ params: PrefillAttentionParams,
                                  layerKind: PrefillAttentionLayerKind) -> PrefillAttentionParams {
        var params = params
        if layerKind == .full {
            params.bidirectionalBlockStart = 0
            params.bidirectionalBlockEnd = 0
        }
        validate(params)
        return params
    }

    private func dispatch(_ commandBuffer: any MTLCommandBuffer, _ pipeline: any MTLComputePipelineState,
                          q: any MTLBuffer, k: any MTLBuffer, v: any MTLBuffer, out: any MTLBuffer,
                          params: PrefillAttentionParams, threads: Int, headsPerGroup: Int,
                          queryGroups: Int? = nil) throws {
        precondition(threads <= pipeline.maxTotalThreadsPerThreadgroup,
                     "prefill attention needs \(threads) threads per threadgroup")
        let enc = try commandBuffer.makeTracedComputeEncoder()
        enc.setComputePipelineState(pipeline)
        enc.setBuffer(q, offset: 0, index: 0)
        enc.setBuffer(k, offset: 0, index: 1)
        enc.setBuffer(v, offset: 0, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        enc.setValue(params, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: queryGroups ?? Int(params.queryCount), height: Int(params.numQHeads) / headsPerGroup, depth: 1),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        enc.endEncoding()
    }

    private static func validate(_ params: PrefillAttentionParams) {
        precondition(params.headDim > 0, "headDim must be positive")
        precondition(params.queryCount > 0, "queryCount must be positive")
        precondition(params.numQHeads > 0, "numQHeads must be positive")
        precondition(params.numKVHeads > 0, "numKVHeads must be positive")
        precondition(params.numQHeads % params.numKVHeads == 0,
                     "numQHeads must be divisible by numKVHeads")
        precondition(params.qTokenStrideElements >= params.numQHeads * params.headDim,
                     "q token stride is too small")
        precondition(params.oTokenStrideElements >= params.numQHeads * params.headDim,
                     "output token stride is too small")
        precondition(params.kvTokenStrideElements >= params.numKVHeads * params.headDim,
                     "KV token stride is too small")
        precondition(params.startPosition + params.queryCount <= params.kvValidCount,
                     "kvValidCount must include all in-flight query rows")
        precondition(params.bidirectionalBlockStart <= params.bidirectionalBlockEnd,
                     "bidirectional block range is invalid")
        precondition(params.bidirectionalBlockEnd <= params.kvValidCount,
                     "bidirectional block exceeds valid KV rows")
    }

    private func roundUp(_ value: Int, toMultipleOf multiple: Int) -> Int {
        ((value + multiple - 1) / multiple) * multiple
    }
}
