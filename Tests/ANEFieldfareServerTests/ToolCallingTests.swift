import Foundation
import Testing
import ANEFieldfareHotpath
@testable import ANEFieldfareServerCore

@Suite struct ToolCallingTests {
    private let parser = GemmaToolCallParser()
    private let defaults = SamplingDefaults(temperature: 0.2, topK: 64, topP: 0.95, maxTokens: nil)

    // MARK: - GemmaToolCallParser

    @Test func parsesStandardAndDottedCalls() throws {
        let call = try parser.parse(
            #"call:vscode.open_file{end:42,path:<|"|>src/main.swift<|"|>,preview:true,start:1}"#,
            allowedTools: ["vscode.open_file"],
            id: "call_1")
        #expect(call.name == "vscode.open_file")
        #expect(call.arguments == .object([
            "end": .integer(42),
            "path": .string("src/main.swift"),
            "preview": .bool(true),
            "start": .integer(1),
        ]))
    }

    @Test func parsesUnquotedStringValues() throws {
        let raw = "call:bash{command:<|\"|>find app -name \"*.php\" -exec wc -c {} + | sort -nr<|\"|>,description: most complex files by size\n}"
        let call = try parser.parse(raw, allowedTools: ["bash"], id: "call_bash")
        #expect(call.name == "bash")
        #expect(call.arguments == .object([
            "command": .string(#"find app -name "*.php" -exec wc -c {} + | sort -nr"#),
            "description": .string("most complex files by size"),
        ]))
    }

    @Test func parsesBareStringsWithCommasBracesAndFollowingKeys() throws {
        let raw = "call:bash{command: find app -exec wc -c {} +,description: list files, sort by size,timeout: 30,}"
        let call = try parser.parse(raw, allowedTools: ["bash"], id: "call_2")
        #expect(call.arguments == .object([
            "command": .string("find app -exec wc -c {} +"),
            "description": .string("list files, sort by size"),
            "timeout": .integer(30),
        ]))
    }

    @Test func doesNotMisparsedKeywordsOrDatesInBareStrings() throws {
        let raw = "call:note{date: 2026-12-20,duration: 30 seconds,flag: true,note: true story,nullish: null value}"
        let call = try parser.parse(raw, allowedTools: ["note"], id: "call_3")
        #expect(call.arguments == .object([
            "date": .string("2026-12-20"),
            "duration": .string("30 seconds"),
            "flag": .bool(true),
            "note": .string("true story"),
            "nullish": .string("null value"),
        ]))
    }

    @Test func parsesMultilineJSONStringAndTrailingCommas() throws {
        let raw = "call:write{content:\"line 1\nline 2\",tags:[\"a\",\"b\",],}"
        let call = try parser.parse(raw, allowedTools: ["write"], id: "call_4")
        #expect(call.arguments == .object([
            "content": .string("line 1\nline 2"),
            "tags": .array([.string("a"), .string("b")]),
        ]))
    }

    @Test func rejectsUndeclaredToolsAndEmptyValues() {
        #expect(throws: GemmaToolCallParserError.unknownTool("other")) {
            _ = try parser.parse(#"call:other{x:1}"#, allowedTools: ["bash"], id: "call_5")
        }
        #expect(throws: GemmaToolCallParserError.malformed) {
            _ = try parser.parse(#"call:bash{command:}"#, allowedTools: ["bash"], id: "call_6")
        }
    }

    // MARK: - GemmaToolSchema

    @Test func normalizesComplexVSCodeAndMCPSchemas() throws {
        let json = """
        {
          "type": "object",
          "$defs": {
            "Filter": {
              "type": "object",
              "properties": {"caseSensitive": {"type": "boolean"}},
              "additionalProperties": false
            }
          },
          "properties": {
            "glob": {"type": ["string", "null"], "description": "Optional glob"},
            "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "filter": {"$ref": "#/$defs/Filter"},
            "metadata": {"type": "object", "additionalProperties": true},
            "tags": {"type": "array", "items": {"type": ["string", "null"]}},
            "kind": {"const": "exact"}
          },
          "required": ["glob"],
          "additionalProperties": false
        }
        """
        let raw = try JSONDecoder().decode(JSONValue.self, from: Data(json.utf8))
        let normalized = GemmaToolSchema.normalizeRoot(raw)
        let root = try #require(normalized.objectValue)
        #expect(root["type"] == .string("object"))
        #expect(root["additionalProperties"] == nil)
        let props = try #require(root["properties"]?.objectValue)
        #expect(props["glob"] == .object([
            "type": .string("string"),
            "description": .string("Optional glob"),
            "nullable": .bool(true),
        ]))
        #expect(props["limit"] == .object([
            "type": .string("integer"),
            "nullable": .bool(true),
        ]))
        #expect(props["filter"] == .object([
            "type": .string("object"),
            "properties": .object(["caseSensitive": .object(["type": .string("boolean")])]),
        ]))
        #expect(props["metadata"] == .object([
            "type": .string("object"),
            "properties": .object([:]),
        ]))
        #expect(props["tags"] == .object([
            "type": .string("array"),
            "items": .object(["type": .string("string"), "nullable": .bool(true)]),
        ]))
        #expect(props["kind"] == .object([
            "type": .string("string"),
            "enum": .array([.string("exact")]),
        ]))
    }

    // MARK: - OpenAIRequestDecoder

    @Test func decodesToolsToolChoiceAndToolHistory() throws {
        let body = """
        {
          "tools": [
            {"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "bash", "description": "Run", "parameters": {"type": "object"}}}
          ],
          "tool_choice": {"type": "function", "function": {"name": "bash"}},
          "messages": [
            {"role": "user", "content": "Check files"},
            {"role": "assistant", "content": null, "tool_calls": [
              {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\\"path\\":\\"a.txt\\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "hello"}
          ]
        }
        """
        let req = try OpenAIRequestDecoder.chat(Data(body.utf8), defaults: defaults)
        #expect(req.parameters.toolNames == ["bash"])
        guard case .toolChat(let messages, let tools) = req.prompt else {
            Issue.record("expected .toolChat")
            return
        }
        #expect(tools.map(\.name) == ["bash"])
        #expect(messages.count == 3)
        #expect(messages[1].toolCalls.first?.name == "read_file")
        #expect(messages[2].role == .tool)
        #expect(messages[2].name == "read_file")
        #expect(messages[2].content == "hello")
    }

    @Test func toolChoiceNoneDeclaresNoTools() throws {
        let body = """
        {
          "tools": [{"type": "function", "function": {"name": "bash"}}],
          "tool_choice": "none",
          "messages": [{"role": "user", "content": "Hi"}]
        }
        """
        let req = try OpenAIRequestDecoder.chat(Data(body.utf8), defaults: defaults)
        #expect(req.parameters.toolNames == nil)
        guard case .chat = req.prompt else {
            Issue.record("expected plain .chat when tool_choice is none and no history replays tools")
            return
        }
    }

    @Test func canonicalizesToolAndRequiredOrderForPrefixCaching() throws {
        let bodyA = """
        {
          "tools": [
            {"type": "function", "function": {"name": "weather__get", "parameters": {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "string"}}, "required": ["b", "a"]}}},
            {"type": "function", "function": {"name": "location__get", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}}
          ],
          "messages": [{"role": "user", "content": "Hi"}]
        }
        """
        let bodyB = """
        {
          "tools": [
            {"type": "function", "function": {"name": "location__get", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "weather__get", "parameters": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "required": ["a", "b"]}}}
          ],
          "messages": [{"role": "user", "content": "Hi"}]
        }
        """
        let reqA = try OpenAIRequestDecoder.chat(Data(bodyA.utf8), defaults: defaults)
        let reqB = try OpenAIRequestDecoder.chat(Data(bodyB.utf8), defaults: defaults)
        #expect(reqA.prompt == reqB.prompt)
        guard case .toolChat(_, let tools) = reqA.prompt else {
            Issue.record("expected .toolChat")
            return
        }
        #expect(tools.map(\.name) == ["location__get", "weather__get"])
        #expect(tools[1].parameters.objectValue?["required"] == .array([.string("a"), .string("b")]))
    }
}
