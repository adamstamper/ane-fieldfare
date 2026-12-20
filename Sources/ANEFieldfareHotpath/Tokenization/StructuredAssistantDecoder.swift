// Ported from TurboFieldfare (github.com/drumih/turbo-fieldfare, Apache-2.0) at f24e598,
// changed so a malformed or unknown tool call is reported instead of failing
// the whole generation.
public import Foundation

public enum StructuredAssistantEvent: Equatable, Sendable {
    /// Visible text for the reply.
    case content(String)
    /// A complete, parsed tool call.
    case toolCall(ParsedToolCall)
    /// A tool call that did not parse (bad syntax, an undeclared tool, or cut
    /// off by a token limit), with the call's raw text.
    case malformedToolCall(text: String, reason: String)
}

/// Splits a Gemma 4 generation, token by token, into visible text and tool
/// calls. Thought-channel text is dropped; `<|tool_call>…<tool_call|>` spans
/// are collected by token ID and parsed when they close.
// SAFETY: Each decoder instance is owned and driven sequentially by a single
// generation task (`OpenAIService`); no concurrent mutation occurs.
public final class StructuredAssistantDecoder: @unchecked Sendable {
    private enum Channel {
        case thought
        case visible
        case label
    }

    private let tokenizer: GFTokenizer
    private let allowedTools: Set<String>
    private let idGenerator: @Sendable () -> String
    private var channel: Channel = .visible
    private var label = ""
    private var toolTokens: [Int32]?
    private var emittedCalls = 0

    public init(tokenizer: GFTokenizer,
                allowedTools: Set<String>,
                idGenerator: @escaping @Sendable () -> String = {
                    "call_" + String(UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(24))
                }) {
        self.tokenizer = tokenizer
        self.allowedTools = allowedTools
        self.idGenerator = idGenerator
    }

    public func consume(tokenID: Int32, delta: String) -> [StructuredAssistantEvent] {
        // A non-empty delta on a control token is text the detokenizer held
        // back from before the token, so it belongs to the channel in effect
        // now. Inside a tool call the payload is re-decoded from its IDs.
        let isControl = tokenID == tokenizer.channelStartID
            || tokenID == tokenizer.channelEndID
            || tokenID == tokenizer.toolCallStartID
            || tokenID == tokenizer.toolCallEndID
            || tokenID == tokenizer.toolResponseID
            || tokenID == tokenizer.toolResponseEndID
        var events: [StructuredAssistantEvent] = []
        if isControl, !delta.isEmpty, toolTokens == nil {
            events = routeText(delta)
        }

        if tokenID == tokenizer.channelStartID, toolTokens == nil {
            label = ""
            channel = .label
            return events
        }
        if tokenID == tokenizer.channelEndID, toolTokens == nil {
            channel = .visible
            return events
        }
        if tokenID == tokenizer.toolCallStartID {
            if let open = toolTokens {
                // A call opened inside another: report the first and restart.
                events.append(malformed(open, reason: "nested tool call"))
            }
            toolTokens = []
            return events
        }
        if tokenID == tokenizer.toolCallEndID {
            guard let tokens = toolTokens else { return events }
            toolTokens = nil
            let text = tokenizer.decode(tokens, skipSpecialTokens: false)
            do {
                let call = try GemmaToolCallParser().parse(
                    text, allowedTools: allowedTools, id: idGenerator())
                emittedCalls += 1
                return events + [.toolCall(call)]
            } catch GemmaToolCallParserError.unknownTool(let name) {
                return events + [.malformedToolCall(text: text, reason: "undeclared tool '\(name)'")]
            } catch {
                return events + [.malformedToolCall(text: text, reason: "unparseable call")]
            }
        }
        if tokenID == tokenizer.toolResponseID || tokenID == tokenizer.toolResponseEndID {
            return events
        }
        if var tokens = toolTokens {
            tokens.append(tokenID)
            if tokens.count * MemoryLayout<Int32>.size > GemmaToolCallParser.maximumBytes {
                toolTokens = nil
                return [malformed(tokens, reason: "tool call too large")]
            }
            toolTokens = tokens
            return []
        }
        return routeText(delta)
    }

    /// Route text flushed at a stop boundary through the current channel.
    public func consumeTail(_ text: String) -> [StructuredAssistantEvent] {
        guard toolTokens == nil, !text.isEmpty else { return [] }
        return routeText(text)
    }

    /// Ends the generation: a call still open (cut off by a token limit) is
    /// reported as malformed.
    public func finish() -> [StructuredAssistantEvent] {
        guard let open = toolTokens else { return [] }
        toolTokens = nil
        return [malformed(open, reason: "tool call was cut off")]
    }

    public var hasToolCalls: Bool { emittedCalls > 0 }

    private func malformed(_ tokens: [Int32], reason: String) -> StructuredAssistantEvent {
        .malformedToolCall(text: tokenizer.decode(tokens, skipSpecialTokens: false), reason: reason)
    }

    private func routeText(_ delta: String) -> [StructuredAssistantEvent] {
        switch channel {
        case .thought:
            return []
        case .visible:
            return delta.isEmpty ? [] : [.content(delta)]
        case .label:
            label += delta
            guard let newline = label.firstIndex(of: "\n") else { return [] }
            let name = label[..<newline].trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            let content = String(label[label.index(after: newline)...])
            channel = name == "final" || name == "answer" ? .visible : .thought
            label = ""
            if channel == .visible, !content.isEmpty {
                return [.content(content)]
            }
            return []
        }
    }
}
