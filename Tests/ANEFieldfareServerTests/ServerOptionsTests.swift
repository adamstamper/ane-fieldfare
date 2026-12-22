import Foundation
import Testing
import ANEFieldfareHotpath
import ANEFieldfareHotpathCLICore
import ANEFieldfareServerCore

/// The server's flags, through the parser it shares with the CLI.
@Suite struct ServerOptionsTests {
    @Test func flagsAndTheirLimits() throws {
        let options = try ServerOptions.parse(
            ["--model", "m", "--port", "0", "--max-context", "65536", "--temperature", "0", "--top-k", "0",
             "--top-p", "0.5", "--max-tokens", "9", "--log-prompts", "/tmp/prompts.log"], environment: [:])
        #expect(options.port == 0 && options.maxContext == 65536 && options.defaults.maxTokens == 9)
        #expect(options.defaults.topK == nil && options.defaults.topP == 0.5)
        #expect(options.promptLogPath == "/tmp/prompts.log")
        #expect(try ServerOptions.parse(["--model", "m"], environment: [:]).defaults == SamplingDefaults())
        #expect(try ServerOptions.parse(
            ["--model", "m"],
            environment: [ServerOptions.promptLogEnvironmentVariable: "/tmp/env-prompts.log"]
        ).promptLogPath == "/tmp/env-prompts.log")
        #expect(throws: ArgsError.helpRequested) { _ = try ServerOptions.parse(["-h"], environment: [:]) }
        #expect(throws: ArgsError.requiredMissing("--model")) { _ = try ServerOptions.parse([], environment: [:]) }
        for (flag, value) in [("--max-context", "15"), ("--temperature", "inf"), ("--top-k", "257"),
                              ("--host", ""), ("--port", "70000"), ("--log-prompts", "")] {
            #expect(throws: ArgsError.invalidValue(flag: flag, value: value)) {
                _ = try ServerOptions.parse(["--model", "m", flag, value], environment: [:])
            }
        }
        #expect(throws: ArgsError.invalidValue(flag: "--top-p", value: "0.5 requires --top-k between 1 and 256")) {
            _ = try ServerOptions.parse(["--model", "m", "--top-k", "0", "--top-p", "0.5"], environment: [:])
        }
    }

    @Test func kvCacheStorage() throws {
        func storage(_ flags: String...) throws -> KVSnapshotStorage {
            try ServerOptions.parse(["--model", "m"] + flags, environment: [:]).snapshotStorage
        }
        #expect(try storage() == KVSnapshotStorage())
        #expect(try storage().directory?.path.hasSuffix("/Library/Caches/ane-fieldfare/kv") == true)
        #expect(try storage("--kv-cache-dir", "off").directory == nil)
        let custom = try storage("--kv-cache-dir", "/tmp/kv", "--kv-cache-max-gb", "3")
        #expect(custom.directory?.path == "/tmp/kv" && custom.maxBytes == 3 << 30)
        #expect(throws: ArgsError.invalidValue(flag: "--kv-cache-max-gb", value: "0")) {
            _ = try storage("--kv-cache-max-gb", "0")
        }
    }

    @Test func promptLoggerAppendsFormattedPrompt() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("prompt-logger-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("prompts.log")
        let logger = PromptLogger(fileURL: file)
        let params = CompletionParameters(
            maxTokens: 128,
            sampling: SamplingParameters(temperature: 0.2, topK: 64, topP: 0.95),
            stop: [])
        logger.record(
            id: "chatcmpl-test",
            route: "/v1/chat/completions",
            promptTokens: 42,
            source: .chat([.init(role: .system, content: "Sys"), .init(role: .user, content: "Hi")]),
            parameters: params,
            stream: true,
            renderedPrompt: "<bos><|turn>system\nSys<turn|>\n<|turn>user\nHi<turn|>\n")
        let written = try String(contentsOf: file, encoding: .utf8)
        #expect(written.contains("id=chatcmpl-test"))
        #expect(written.contains("prompt_tokens=42"))
        #expect(written.contains("temperature=0.2"))
        #expect(written.contains("system_turn_chars=3"))
        #expect(written.contains("--- RENDERED PROMPT ---\n<bos><|turn>system\nSys<turn|>"))
    }
}
