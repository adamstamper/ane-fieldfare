// Ported from TurboFieldfare (github.com/drumih/turbo-fieldfare, Apache-2.0) at f24e598.
import Foundation

public struct ParsedToolCall: Equatable, Sendable {
    public let id: String
    public let name: String
    public let arguments: JSONValue
    public let argumentsJSON: String

    public init(id: String,
                name: String,
                arguments: JSONValue,
                argumentsJSON: String) {
        self.id = id
        self.name = name
        self.arguments = arguments
        self.argumentsJSON = argumentsJSON
    }
}

public enum GemmaToolCallParserError: Error, Equatable {
    case malformed
    case unknownTool(String)
    case oversized
}

public struct GemmaToolCallParser: Sendable {
    public static let maximumBytes = 256 * 1024

    public init() {}

    public static func isRepresentableObjectKey(_ key: String) -> Bool {
        !key.isEmpty && key.allSatisfy {
            $0.isLetter || $0.isNumber || "_-.$".contains($0)
        }
    }

    public func parse(_ text: String,
                      allowedTools: Set<String>,
                      id: String) throws -> ParsedToolCall {
        guard text.utf8.count <= Self.maximumBytes else {
            throw GemmaToolCallParserError.oversized
        }
        var parser = Parser(text)
        try parser.consume("call:")
        let name = try parser.identifier()
        guard allowedTools.contains(name) else {
            throw GemmaToolCallParserError.unknownTool(name)
        }
        let arguments = try parser.object()
        parser.skipWhitespace()
        guard parser.isAtEnd else { throw GemmaToolCallParserError.malformed }
        return ParsedToolCall(id: id,
                              name: name,
                              arguments: arguments,
                              argumentsJSON: try arguments.encoded())
    }
}

private struct Parser {
    private let characters: [Character]
    private var index = 0

    init(_ text: String) {
        characters = Array(text)
    }

    var isAtEnd: Bool { index == characters.count }

    mutating func skipWhitespace() {
        while index < characters.count, characters[index].isWhitespace { index += 1 }
    }

    mutating func consume(_ literal: String) throws {
        skipWhitespace()
        let value = Array(literal)
        guard index + value.count <= characters.count,
              Array(characters[index..<(index + value.count)]) == value else {
            throw GemmaToolCallParserError.malformed
        }
        index += value.count
    }

    mutating func identifier() throws -> String {
        skipWhitespace()
        let start = index
        while index < characters.count {
            let character = characters[index]
            guard character.isLetter || character.isNumber || character == "_" || character == "-" || character == "." else {
                break
            }
            index += 1
        }
        guard index > start else { throw GemmaToolCallParserError.malformed }
        return String(characters[start..<index])
    }

    mutating func object() throws -> JSONValue {
        try consume("{")
        var result: [String: JSONValue] = [:]
        skipWhitespace()
        if take("}") { return .object(result) }
        while true {
            let key = try objectKey()
            try consume(":")
            result[key] = try value(inObject: true)
            skipWhitespace()
            if take("}") { return .object(result) }
            try consume(",")
            skipWhitespace()
            if take("}") { return .object(result) }
        }
    }

    mutating func value(inObject: Bool) throws -> JSONValue {
        skipWhitespace()
        if starts(with: "<|\"|>") { return .string(try gemmaString()) }
        if starts(with: "\"") { return .string(try jsonString()) }
        if starts(with: "{") { return try object() }
        if starts(with: "[") { return try array() }
        if takeKeyword("true") { return .bool(true) }
        if takeKeyword("false") { return .bool(false) }
        if takeKeyword("null") { return .null }
        if let numeric = tryNumber() { return numeric }
        return .string(try bareString(inObject: inObject))
    }

    mutating func objectKey() throws -> String {
        skipWhitespace()
        guard !isAtEnd else { throw GemmaToolCallParserError.malformed }

        let key: String
        switch characters[index] {
        case "\"":
            key = try jsonString()
        case "<":
            key = try gemmaString()
        default:
            let start = index
            while index < characters.count {
                let character = characters[index]
                guard character.isLetter
                        || character.isNumber
                        || "_-.$".contains(character) else {
                    break
                }
                index += 1
            }
            key = String(characters[start..<index])
        }

        guard GemmaToolCallParser.isRepresentableObjectKey(key) else {
            throw GemmaToolCallParserError.malformed
        }
        return key
    }

    mutating func array() throws -> JSONValue {
        try consume("[")
        var result: [JSONValue] = []
        skipWhitespace()
        if take("]") { return .array(result) }
        while true {
            result.append(try value(inObject: false))
            skipWhitespace()
            if take("]") { return .array(result) }
            try consume(",")
            skipWhitespace()
            if take("]") { return .array(result) }
        }
    }

    mutating func gemmaString() throws -> String {
        try consume("<|\"|>")
        var result = ""
        while !isAtEnd {
            if starts(with: "<|\"|>") {
                try consume("<|\"|>")
                return result
            }
            // Gemma's native delimiters enclose literal text.
            result.append(characters[index])
            index += 1
        }
        throw GemmaToolCallParserError.malformed
    }

    mutating func jsonString() throws -> String {
        try consume("\"")
        var result = ""
        while !isAtEnd {
            let character = characters[index]
            index += 1
            if character == "\"" { return result }
            if character == "\\" {
                result += try escapedFragment()
            } else {
                guard character.unicodeScalars.allSatisfy({
                    $0.value >= 0x20 || $0 == "\n" || $0 == "\r" || $0 == "\t"
                }) else {
                    throw GemmaToolCallParserError.malformed
                }
                result.append(character)
            }
        }
        throw GemmaToolCallParserError.malformed
    }

    mutating func escapedFragment() throws -> String {
        guard index < characters.count else { throw GemmaToolCallParserError.malformed }
        let escape = characters[index]
        index += 1
        switch escape {
        case "\"": return "\""
        case "\\": return "\\"
        case "/": return "/"
        case "b": return "\u{8}"
        case "f": return "\u{c}"
        case "n": return "\n"
        case "r": return "\r"
        case "t": return "\t"
        case "u":
            let first = try unicodeCodeUnit()
            let scalar: UInt32
            if (0xD800...0xDBFF).contains(first) {
                guard index + 2 <= characters.count,
                      characters[index] == "\\",
                      characters[index + 1] == "u" else {
                    throw GemmaToolCallParserError.malformed
                }
                index += 2
                let second = try unicodeCodeUnit()
                guard (0xDC00...0xDFFF).contains(second) else {
                    throw GemmaToolCallParserError.malformed
                }
                scalar = 0x10000
                    + (UInt32(first - 0xD800) << 10)
                    + UInt32(second - 0xDC00)
            } else {
                guard !(0xDC00...0xDFFF).contains(first) else {
                    throw GemmaToolCallParserError.malformed
                }
                scalar = UInt32(first)
            }
            guard let unicode = UnicodeScalar(scalar) else {
                throw GemmaToolCallParserError.malformed
            }
            return String(unicode)
        default: throw GemmaToolCallParserError.malformed
        }
    }

    mutating func unicodeCodeUnit() throws -> UInt16 {
        guard index + 4 <= characters.count else {
            throw GemmaToolCallParserError.malformed
        }
        var value: UInt16 = 0
        for _ in 0..<4 {
            guard let digit = characters[index].hexDigitValue else {
                throw GemmaToolCallParserError.malformed
            }
            value = value * 16 + UInt16(digit)
            index += 1
        }
        return value
    }

    mutating func tryNumber() -> JSONValue? {
        let start = index
        while index < characters.count,
              "-+0123456789.eE".contains(characters[index]) {
            index += 1
        }
        guard index > start, isFollowedByValueDelimiter(at: index) else {
            index = start
            return nil
        }
        let literal = String(characters[start..<index])
        guard literal.range(
            of: #"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$"#,
            options: .regularExpression) != nil else {
            index = start
            return nil
        }
        if !literal.contains(where: { ".eE".contains($0) }) {
            if let value = Int64(literal) { return .integer(value) }
            if let value = UInt64(literal) { return .unsignedInteger(value) }
        }
        guard let value = Decimal(
            string: literal,
            locale: Locale(identifier: "en_US_POSIX")),
              !value.isNaN else {
            index = start
            return nil
        }
        return .decimal(value)
    }

    /// Fallback for string values where the model omits `<|"|>` delimiters,
    /// e.g. `description: most complex files by size\n}`.
    mutating func bareString(inObject: Bool) throws -> String {
        let start = index
        var braceDepth = 0
        var bracketDepth = 0
        while index < characters.count {
            let ch = characters[index]
            if ch == "{" {
                braceDepth += 1
            } else if ch == "}" {
                if braceDepth > 0 {
                    braceDepth -= 1
                } else if inObject {
                    break
                }
            } else if ch == "[" {
                bracketDepth += 1
            } else if ch == "]" {
                if bracketDepth > 0 {
                    bracketDepth -= 1
                } else if !inObject {
                    break
                }
            } else if ch == ",", braceDepth == 0, bracketDepth == 0 {
                if !inObject || looksLikeNextObjectEntry(afterCommaAt: index) {
                    break
                }
            }
            index += 1
        }
        var text = String(characters[start..<index]).trimmingCharacters(in: .whitespacesAndNewlines)
        if text.hasSuffix("<|\"|>") {
            text = String(text.dropLast(5)).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard !text.isEmpty else {
            throw GemmaToolCallParserError.malformed
        }
        return text
    }

    /// True if the position after a `,` begins either `}` (trailing comma) or
    /// another `key:` entry in the enclosing object.
    private func looksLikeNextObjectEntry(afterCommaAt commaIndex: Int) -> Bool {
        var p = commaIndex + 1
        while p < characters.count, characters[p].isWhitespace { p += 1 }
        guard p < characters.count else { return false }
        if characters[p] == "}" { return true }
        if characters[p] == "\"" {
            p += 1
            while p < characters.count {
                if characters[p] == "\\" {
                    p += 2
                } else if characters[p] == "\"" {
                    p += 1
                    break
                } else {
                    p += 1
                }
            }
        } else if starts(with: "<|\"|>", at: p) {
            p += 5
            while p < characters.count, !starts(with: "<|\"|>", at: p) { p += 1 }
            guard p < characters.count else { return false }
            p += 5
        } else {
            let keyStart = p
            while p < characters.count {
                let c = characters[p]
                guard c.isLetter || c.isNumber || "_-.$".contains(c) else { break }
                p += 1
            }
            guard p > keyStart else { return false }
        }
        while p < characters.count, characters[p].isWhitespace { p += 1 }
        return p < characters.count && characters[p] == ":"
    }

    private func isFollowedByValueDelimiter(at pos: Int) -> Bool {
        var p = pos
        while p < characters.count, characters[p].isWhitespace { p += 1 }
        guard p < characters.count else { return true }
        let next = characters[p]
        return next == "," || next == "}" || next == "]"
    }

    func starts(with literal: String, at pos: Int? = nil) -> Bool {
        let start = pos ?? index
        let value = Array(literal)
        return start + value.count <= characters.count
            && Array(characters[start..<(start + value.count)]) == value
    }

    mutating func take(_ literal: Character) -> Bool {
        skipWhitespace()
        guard index < characters.count, characters[index] == literal else { return false }
        index += 1
        return true
    }

    mutating func takeKeyword(_ literal: String) -> Bool {
        guard starts(with: literal),
              isFollowedByValueDelimiter(at: index + literal.count) else {
            return false
        }
        index += literal.count
        return true
    }
}
