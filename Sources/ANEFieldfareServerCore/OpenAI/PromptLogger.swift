public import Foundation
import ANEFieldfareHotpath
import Synchronization

/// Appends full incoming prompts (with header metadata and token/character
/// breakdown) to a single UTF-8 log file when `--log-prompts` is configured.
public final class PromptLogger: Sendable {
    public let fileURL: URL
    private let logError: @Sendable (String) -> Void
    private let lock = Mutex<Void>(())

    public init(fileURL: URL, logError: @escaping @Sendable (String) -> Void = { _ in }) {
        self.fileURL = fileURL
        self.logError = logError
    }

    public func record(id: String,
                       route: String,
                       promptTokens: Int,
                       source: PromptSource,
                       parameters: CompletionParameters,
                       stream: Bool,
                       renderedPrompt: String) {
        let timestamp = Date().ISO8601Format()
        var parts = [
            "[\(timestamp)]",
            "id=\(id)",
            "route=\(route)",
            "prompt_tokens=\(promptTokens)",
            "stream=\(stream)",
            "temperature=\(parameters.sampling.temperature)",
        ]
        if let topK = parameters.sampling.topK { parts.append("top_k=\(topK)") }
        if let topP = parameters.sampling.topP { parts.append("top_p=\(topP)") }
        if let maxTokens = parameters.maxTokens { parts.append("max_tokens=\(maxTokens)") }

        var detailLines: [String] = []
        switch source {
        case .chat(let messages):
            parts.append("messages=\(messages.count)")
            parts.append("tools=0")
        case .toolChat(let messages, let tools):
            parts.append("messages=\(messages.count)")
            parts.append("tools=\(tools.count)")
            if !tools.isEmpty {
                detailLines.append("tools: " + tools.map(\.name).joined(separator: ", "))
            }
        case .text:
            parts.append("kind=text")
        case .tokens:
            parts.append("kind=tokens")
        }

        if let systemRange = Self.systemTurnRange(in: renderedPrompt) {
            let systemBlock = renderedPrompt[systemRange]
            if let toolStart = systemBlock.range(of: "<|tool>") {
                let sysChars = systemBlock.distance(from: systemBlock.startIndex, to: toolStart.lowerBound)
                let toolChars = systemBlock.distance(from: toolStart.lowerBound, to: systemBlock.endIndex)
                detailLines.append("system_turn_chars=\(systemBlock.count) (system_text=\(sysChars), tool_declarations=\(toolChars))")
            } else {
                detailLines.append("system_turn_chars=\(systemBlock.count)")
            }
        }

        var entry = "================================================================================\n"
        entry += parts.joined(separator: " ") + "\n"
        for line in detailLines {
            entry += line + "\n"
        }
        entry += "--- RENDERED PROMPT ---\n"
        entry += renderedPrompt
        if !renderedPrompt.hasSuffix("\n") {
            entry += "\n"
        }
        entry += "\n"

        let data = Data(entry.utf8)
        let url = fileURL
        let onError = logError
        lock.withLock { _ in
            do {
                let dir = url.deletingLastPathComponent()
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                if !FileManager.default.fileExists(atPath: url.path) {
                    FileManager.default.createFile(atPath: url.path, contents: nil)
                }
                let handle = try FileHandle(forWritingTo: url)
                defer { try? handle.close() }
                try handle.seekToEnd()
                try handle.write(contentsOf: data)
            } catch {
                onError("[prompt-log] failed to append to \(url.path): \(error)")
            }
        }
    }

    private static func systemTurnRange(in text: String) -> Range<String.Index>? {
        guard let start = text.range(of: "<|turn>system\n"),
              let end = text.range(of: "<turn|>", range: start.upperBound..<text.endIndex) else {
            return nil
        }
        return start.upperBound..<end.lowerBound
    }
}
