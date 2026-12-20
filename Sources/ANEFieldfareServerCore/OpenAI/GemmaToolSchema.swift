import ANEFieldfareHotpath

/// Normalizes incoming OpenAI / JSON Schema parameter schemas into the subset
/// accepted by Gemma 4's bundled `chat_template.jinja`.
///
/// The bundled template applies `| upper` unconditionally to every property's
/// `type` and assumes every `object` schema carries a `properties` map (otherwise
/// treating extra keywords like `additionalProperties` as properties). Real-world
/// clients (VS Code, MCP servers, Pydantic, Zod) routinely emit `type: ["string",
/// "null"]`, `anyOf`/`oneOf`, `allOf`, `$defs`/`$ref`, `const`, and object schemas
/// without `properties`. This keeps the schema semantics while preventing Jinja
/// runtime failures.
enum GemmaToolSchema {
    private static let validTypes: Set<String> = [
        "object", "array", "string", "integer", "number", "boolean",
    ]
    private static let maxDepth = 16

    static func normalizeRoot(_ schema: JSONValue?) -> JSONValue {
        let root = schema ?? .object(["type": .string("object"), "properties": .object([:])])
        let defs = collectDefs(from: root)
        return normalize(root, defs: defs, depth: 0, isRoot: true)
    }

    private static func collectDefs(from root: JSONValue) -> [String: JSONValue] {
        guard case .object(let obj) = root else { return [:] }
        var defs: [String: JSONValue] = [:]
        for key in ["definitions", "$defs"] {
            if case .object(let map) = obj[key] {
                for (name, value) in map {
                    defs[name] = value
                }
            }
        }
        return defs
    }

    private static func resolveRef(_ ref: String, defs: [String: JSONValue]) -> [String: JSONValue]? {
        for prefix in ["#/$defs/", "#/definitions/"] {
            if ref.hasPrefix(prefix) {
                let name = String(ref.dropFirst(prefix.count))
                if case .object(let target) = defs[name] {
                    return target
                }
            }
        }
        return nil
    }

    private static func normalize(_ node: JSONValue, defs: [String: JSONValue],
                                  depth: Int, isRoot: Bool = false) -> JSONValue {
        if depth > maxDepth {
            return isRoot
                ? .object(["type": .string("object"), "properties": .object([:])])
                : .object(["type": .string("string")])
        }
        guard case .object(var obj) = node else {
            return isRoot
                ? .object(["type": .string("object"), "properties": .object([:])])
                : .object(["type": .string("string")])
        }

        // Resolve local $ref, preserving sibling annotations like description.
        if case .string(let ref) = obj["$ref"], let target = resolveRef(ref, defs: defs) {
            var merged = target
            for (k, v) in obj where k != "$ref" {
                merged[k] = v
            }
            return normalize(.object(merged), defs: defs, depth: depth + 1, isRoot: isRoot)
        }

        // Flatten allOf into the current object.
        if case .array(let allOf) = obj["allOf"] {
            var mergedProps = obj["properties"]?.objectValue ?? [:]
            var mergedReq: [JSONValue] = {
                if case .array(let r) = obj["required"] { return r }
                return []
            }()
            for entry in allOf {
                var resolved = entry
                if case .object(let e) = entry, case .string(let ref) = e["$ref"],
                   let target = resolveRef(ref, defs: defs) {
                    resolved = .object(target)
                }
                guard case .object(let e) = resolved else { continue }
                if obj["type"] == nil, let t = e["type"] { obj["type"] = t }
                if obj["description"] == nil, let d = e["description"] { obj["description"] = d }
                if case .object(let props) = e["properties"] {
                    for (k, v) in props { mergedProps[k] = v }
                }
                if case .array(let req) = e["required"] {
                    for r in req where !mergedReq.contains(r) { mergedReq.append(r) }
                }
            }
            if !mergedProps.isEmpty { obj["properties"] = .object(mergedProps) }
            if !mergedReq.isEmpty { obj["required"] = .array(mergedReq) }
        }

        var nullable = obj["nullable"] == .bool(true)

        // Unwrap anyOf / oneOf when no explicit type is given.
        if obj["type"] == nil {
            let branches: [JSONValue]? = {
                if case .array(let b) = obj["anyOf"] { return b }
                if case .array(let b) = obj["oneOf"] { return b }
                return nil
            }()
            if let branches {
                var nonNull: [[String: JSONValue]] = []
                for branch in branches {
                    guard case .object(var b) = branch else { continue }
                    if case .string(let ref) = b["$ref"], let target = resolveRef(ref, defs: defs) {
                        var merged = target
                        for (k, v) in b where k != "$ref" { merged[k] = v }
                        b = merged
                    }
                    if b["type"] == .string("null") {
                        nullable = true
                    } else {
                        nonNull.append(b)
                    }
                }
                if var chosen = nonNull.first {
                    if chosen["description"] == nil, let desc = obj["description"] {
                        chosen["description"] = desc
                    }
                    if nullable { chosen["nullable"] = .bool(true) }
                    return normalize(.object(chosen), defs: defs, depth: depth + 1, isRoot: isRoot)
                }
            }
        }

        // Resolve single string type.
        var resolvedType: String?
        switch obj["type"] {
        case .string(let s)?:
            let lower = s.lowercased()
            if lower == "null" {
                nullable = true
            } else {
                resolvedType = lower
            }
        case .array(let arr)?:
            for item in arr {
                guard case .string(let s) = item else { continue }
                let lower = s.lowercased()
                if lower == "null" {
                    nullable = true
                } else if resolvedType == nil {
                    resolvedType = lower
                }
            }
        default:
            break
        }

        if resolvedType == nil {
            if obj["properties"] != nil {
                resolvedType = "object"
            } else if obj["items"] != nil {
                resolvedType = "array"
            } else if let c = obj["const"] {
                switch c {
                case .string: resolvedType = "string"
                case .integer, .unsignedInteger: resolvedType = "integer"
                case .number, .decimal: resolvedType = "number"
                case .bool: resolvedType = "boolean"
                default: resolvedType = "string"
                }
            } else {
                resolvedType = isRoot ? "object" : "string"
            }
        }

        var type = resolvedType ?? (isRoot ? "object" : "string")
        if isRoot { type = "object" }
        if !validTypes.contains(type) { type = "string" }

        var out: [String: JSONValue] = ["type": .string(type)]
        if case .string(let desc) = obj["description"], !desc.isEmpty {
            out["description"] = .string(desc)
        }
        if nullable && !isRoot {
            out["nullable"] = .bool(true)
        }

        switch type {
        case "object":
            var normProps: [String: JSONValue] = [:]
            if case .object(let props) = obj["properties"] {
                for (key, value) in props {
                    normProps[key] = normalize(value, defs: defs, depth: depth + 1)
                }
            }
            out["properties"] = .object(normProps)
            if case .array(let req) = obj["required"] {
                let strings = Set(req.compactMap { value -> String? in
                    guard case .string(let s) = value else { return nil }
                    return s
                }).sorted().map(JSONValue.string)
                if !strings.isEmpty {
                    out["required"] = .array(strings)
                }
            }
        case "array":
            if let items = obj["items"], case .object = items {
                out["items"] = normalize(items, defs: defs, depth: depth + 1)
            }
        case "string":
            if case .array(let vals) = obj["enum"] {
                let strings = vals.compactMap { value -> JSONValue? in
                    switch value {
                    case .string: return value
                    case .integer(let n): return .string(String(n))
                    case .unsignedInteger(let n): return .string(String(n))
                    case .bool(let b): return .string(b ? "true" : "false")
                    default: return nil
                    }
                }
                if !strings.isEmpty {
                    out["enum"] = .array(strings)
                }
            } else if case .string(let c) = obj["const"] {
                out["enum"] = .array([.string(c)])
            }
        default:
            break
        }

        return .object(out)
    }
}
