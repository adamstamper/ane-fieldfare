public import Foundation
public import ANEFieldfareHotpath
import ANEFieldfareHotpathCLICore

/// The loaded Gemma model: one runner, its sampling scratch, and the optional
/// DFlash drafter, generating through the same `runRawCompletion` loop and
/// `selectLogitProducer` decision as the CLI.
///
/// The runner is built with the fused head, so greedy requests take the
/// hot-vocabulary head and sampled requests sample on the GPU, both through
/// the drafter when one is loaded, exactly as the CLI does; a request with a
/// repetition penalty goes through `LogitsHeadProducer`, the logits head a
/// CLI run with a penalty takes.
public final class ModelEngine: CompletionEngine {
    public struct Options: Sendable {
        public var modelURL: URL
        public var drafterURL: URL?
        public var maxContext: Int
        public var backend: RuntimeBackend
        public var faultPolicy: RuntimeFaultPolicy
        public var earlyExpertRead: RuntimeEarlyExpertRead
        public var snapshotStorage: KVSnapshotStorage

        public init(modelURL: URL, drafterURL: URL?, maxContext: Int, backend: RuntimeBackend,
                    faultPolicy: RuntimeFaultPolicy, earlyExpertRead: RuntimeEarlyExpertRead,
                    snapshotStorage: KVSnapshotStorage) {
            self.modelURL = modelURL
            self.drafterURL = drafterURL
            self.maxContext = maxContext
            self.backend = backend
            self.faultPolicy = faultPolicy
            self.earlyExpertRead = earlyExpertRead
            self.snapshotStorage = snapshotStorage
        }
    }

    public let tokenizer: GFTokenizer
    public let maxContext: Int
    /// The largest prefill chunk a request may use; the KV ring is sized for it.
    public let maxPrefillChunkTokens: Int
    private let context: MetalContext
    private let runner: RealForwardRunner
    private let scratch: RawCompletionScratch
    private let drafter: DFlashDrafter?
    /// The tokens in the runner's KV cache after the last request that
    /// completed, and the decode path that wrote them; nil after a failed or
    /// cancelled request, whose cache state is unknown. Requests run one at a
    /// time, so this is never read and written concurrently.
    private var cached: (tokens: [Int32], path: String)?
    private let snapshotStore: KVSnapshotStore
    /// The last speculative request's step costs, the next one's estimates.
    private var speculationPolicy: SpeculationPolicy?

    public var hasDrafter: Bool { drafter != nil }

    public init(options: Options, tokenizer: GFTokenizer) async throws {
        // Every request's chunk is chosen from its prompt length as the CLI's
        // `--prefill-chunk-tokens auto` chooses it; the runner's KV ring has to
        // hold the largest one the context allows.
        let maxChunk = PrefillRuntimeConfig.autoChunkTokens(promptTokens: options.maxContext)
        // The CLI's own validation, with the CLI's greedy head:
        // `forceLogitsHead` false.
        let runtime = try Args.runtimeConfiguration(
            backend: options.backend, prefillChunkTokens: maxChunk, faultPolicy: options.faultPolicy,
            earlyExpertRead: options.earlyExpertRead, forceLogitsHead: false)
        let context = try MetalContext()
        let model = try Model.load(directoryURL: options.modelURL, device: context.device)
        let runner = try RealForwardRunner(model: model, context: context, maxContext: options.maxContext,
                                           runtimeConfiguration: runtime)
        self.scratch = try RawCompletionScratch(context: context, vocab: model.config.vocabSize)
        if let drafterURL = options.drafterURL {
            self.drafter = try await DFlashDrafter(directory: drafterURL, model: model, context: context,
                                             maxContext: options.maxContext)
        } else {
            self.drafter = nil
        }
        self.snapshotStore = KVSnapshotStore(
            storage: options.snapshotStorage,
            model: try KVSnapshotStore.identity(manifest: options.modelURL.appendingPathComponent("manifest.json")),
            drafterID: try options.drafterURL.map {
                try KVSnapshotStore.identity(manifest: $0.appendingPathComponent("config.json"),
                                             files: [$0.appendingPathComponent("model.safetensors")])
            })
        self.tokenizer = tokenizer
        self.maxContext = options.maxContext
        self.maxPrefillChunkTokens = maxChunk
        self.context = context
        self.runner = runner
    }

    public func complete(promptIDs: [Int32], config: GenerationConfig,
                         onProgress: (RawDecodeProgress) -> Void) async throws -> EngineCompletion {
        let prefill = PrefillRuntimeConfig.production(
            chunkTokens: PrefillRuntimeConfig.autoChunkTokens(promptTokens: promptIDs.count,
                                                              cap: maxPrefillChunkTokens))
        // A decoder per request: its policy starts from the last one's
        // measured step costs but learns this text's acceptance afresh, and
        // releasing it detaches the drafter's feature tap, which requests
        // without it must not pay for. Greedy and sampled requests both use
        // it; a repetition penalty needs host logits and cannot.
        let speculative: SpeculativeDecoder?
        if config.repetitionPenalty == 1, let drafter {
            speculative = try SpeculativeDecoder(runner: runner, drafter: drafter, startingPolicy: speculationPolicy)
        } else {
            speculative = nil
        }
        let producer = selectLogitProducer(runner: runner, speculative: speculative, config: config,
                                           prefillConfig: prefill, hasImages: false)
        let path: String
        switch producer {
        case is SpeculativeDecoder: path = "speculative"
        case is HotHeadDecoder: path = "hot-head"
        case is LogitsHeadProducer: path = "sampled"
        default: path = config.isPureGreedy ? "plain" : "sampled"
        }
        // A chat re-sends its whole history: keep the prefix still cached and
        // prefill only what follows. Only on the path that wrote the cache —
        // a speculative request also needs the drafter's context rows, which
        // other paths do not write. When an unrelated request arrives, spill
        // the active KV state to disk so returning chats can restore it.
        snapshotStore.dropDeletedFiles()
        var ramReuse = 0
        if let cached, cached.path == path {
            // The prompt's last token is always prefilled, for its seed.
            ramReuse = min(KVSnapshotStore.commonPrefixLength(cached.tokens, promptIDs), promptIDs.count - 1)
        }
        let ramValid = ramReuse > 0 && runner.canRewind(to: ramReuse)
        let diskMatch = snapshotStore.bestMatch(for: promptIDs, path: path,
                                                maxRewindTokens: runner.kvMaxRewindTokens,
                                                maxContext: maxContext)
        var reuse = 0
        let ramBeatsDisk = diskMatch.map { ramReuse >= $0.match } ?? true
        if ramValid && ramBeatsDisk {
            if let prev = cached, prev.tokens.count >= snapshotStore.minTokens, ramReuse < snapshotStore.minTokens {
                snapshotStore.save(tokens: prev.tokens, path: prev.path, runner: runner,
                                   drafter: prev.path == "speculative" ? drafter : nil)
            }
            reuse = ramReuse
        } else if let disk = diskMatch {
            if let prev = cached {
                snapshotStore.save(tokens: prev.tokens, path: prev.path, runner: runner,
                                   drafter: prev.path == "speculative" ? drafter : nil,
                                   preservingID: disk.entry.id)
            }
            if snapshotStore.restore(entry: disk.entry, matchTokens: disk.match, runner: runner,
                                     drafter: disk.entry.hasDrafter ? drafter : nil),
               runner.canRewind(to: disk.match) {
                reuse = disk.match
            }
        } else if let prev = cached {
            logCacheMiss(prev: prev.tokens, curr: promptIDs, common: ramReuse,
                         canRewind: runner.canRewind(to: ramReuse),
                         highWater: runner.kvHighWaterPosition)
            snapshotStore.save(tokens: prev.tokens, path: prev.path, runner: runner,
                               drafter: prev.path == "speculative" ? drafter : nil)
        }
        cached = nil

        // When prefilling past a large static system+tools turn that isn't
        // already snapshotted, checkpoint right at `<turn|>` so brand-new chats
        // sharing the same system/tools prefix restore in <1s instead of cold-prefilling.
        var prefixCheckpoint: (length: Int, onReached: () -> Void)?
        if snapshotStore.maxPrefixSlots > 0,
           let prefixEnd = systemPrefixEnd(in: promptIDs),
           reuse < prefixEnd,
           !snapshotStore.hasExactPrefix(tokens: promptIDs[..<prefixEnd], path: path) {
            let prefixTokens = Array(promptIDs[..<prefixEnd])
            let saveDrafter = path == "speculative" ? drafter : nil
            prefixCheckpoint = (length: prefixEnd, onReached: {
                self.snapshotStore.save(tokens: prefixTokens, path: path, kind: .prefix,
                                        runner: self.runner, drafter: saveDrafter)
            })
        }

        let result = try await runRawCompletion(
            producer: producer,
            tokenizer: tokenizer,
            promptIds: promptIDs,
            config: config,
            context: context,
            scratch: scratch,
            prefillConfig: prefill,
            reusingPrefix: reuse,
            prefixCheckpoint: prefixCheckpoint,
            onProgress: onProgress)
        if let speculative { speculationPolicy = speculative.policy.forNextGeneration() }
        if result.kvBackedTokenIDs.count == result.kvPosition {
            if let speculative {
                try? speculative.settleForSnapshot(at: result.kvPosition)
            }
            cached = (result.kvBackedTokenIDs, path)
        }
        return EngineCompletion(result: result, decodePath: path)
    }

    /// Returns the exclusive token index right after the initial `<|turn>system\n...<turn|>`
    /// block when that block is large enough to be worth sharing across chats.
    private func systemPrefixEnd(in promptIDs: [Int32]) -> Int? {
        guard promptIDs.count > snapshotStore.minTokens else { return nil }
        let header = tokenizer.decode(Array(promptIDs.prefix(6)), skipSpecialTokens: false)
        guard header.contains("<|turn>system\n") else { return nil }
        guard let endIdx = promptIDs.firstIndex(of: tokenizer.endOfTurnID) else { return nil }
        let end = endIdx + 1
        guard end >= snapshotStore.minTokens, end < promptIDs.count else { return nil }
        return end
    }

    private func logCacheMiss(prev: [Int32], curr: [Int32], common: Int, canRewind: Bool, highWater: Int) {
        func snippet(_ ids: [Int32]) -> String {
            let lo = max(0, common - 6)
            let hi = min(ids.count, common + 14)
            guard lo < hi else { return "" }
            return tokenizer.decode(Array(ids[lo..<hi]), skipSpecialTokens: false)
                .replacingOccurrences(of: "\n", with: "\\n")
        }
        let line = "[kv-cache] miss prev=\(prev.count)tok curr=\(curr.count)tok common=\(common)tok highWater=\(highWater) canRewind=\(canRewind) prev=\"\(snippet(prev))\" curr=\"\(snippet(curr))\"\n"
        FileHandle.standardError.write(Data(line.utf8))
    }
}
