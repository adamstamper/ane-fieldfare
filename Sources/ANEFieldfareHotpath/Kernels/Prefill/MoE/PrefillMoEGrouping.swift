import Foundation

@frozen
public struct PrefillMoEGroup: Equatable, Sendable {
    public var expert: UInt32
    public var pairStart: UInt32
    public var pairCount: UInt32

    public init(expert: UInt32, pairStart: UInt32, pairCount: UInt32) {
        self.expert = expert
        self.pairStart = pairStart
        self.pairCount = pairCount
    }
}

@frozen
public struct PrefillMoETile: Equatable, Sendable {
    public var groupStart: UInt32
    public var groupCount: UInt32
    public var pairStart: UInt32
    public var pairCount: UInt32

    public init(groupStart: UInt32, groupCount: UInt32, pairStart: UInt32, pairCount: UInt32) {
        self.groupStart = groupStart
        self.groupCount = groupCount
        self.pairStart = pairStart
        self.pairCount = pairCount
    }
}

public struct PrefillMoEGroupedRoutes: Equatable, Sendable {
    public let sortedPairs: [PrefillTokenExpertPair]
    public let groups: [PrefillMoEGroup]
    public let tiles: [PrefillMoETile]
}

enum PrefillMoEGroupingError: Error, Equatable, CustomStringConvertible {
    case expertOutOfRange(UInt32)

    public var description: String {
        switch self {
        case .expertOutOfRange(let value):
            return "route expert \(value) is out of range"
        }
    }
}

enum PrefillMoEGrouping {
    /// Pairs per expert. The experts come from the GPU router, so an ID out
    /// of range throws; everything else was built on the host from them.
    private static func countByExpert(_ pairs: [PrefillTokenExpertPair], numExperts: Int) throws -> [Int] {
        var counts = [Int](repeating: 0, count: numExperts)
        for pair in pairs {
            guard pair.expert < UInt32(numExperts) else {
                throw PrefillMoEGroupingError.expertOutOfRange(pair.expert)
            }
            counts[Int(pair.expert)] += 1
        }
        return counts
    }

    /// The experts `pairs` route to, ascending.
    static func distinctExperts(_ pairs: [PrefillTokenExpertPair], numExperts: Int) throws -> [Int] {
        let counts = try countByExpert(pairs, numExperts: numExperts)
        return counts.indices.filter { counts[$0] > 0 }
    }

    static func groupTokenExpertPairs(
        _ pairs: [PrefillTokenExpertPair],
        queryCount: Int,
        topK: Int,
        numExperts: Int,
        tileExpertCount: Int,
        expertSortKeys: [UInt64]? = nil
    ) throws -> PrefillMoEGroupedRoutes {
        precondition(queryCount >= 0 && topK > 0 && numExperts > 0 && (1...16).contains(tileExpertCount))
        precondition(pairs.count <= queryCount * topK)
        precondition(expertSortKeys.map { $0.count == numExperts } ?? true)
        // The router emits pairs in (token, rank) order, so bucketing them by
        // expert is the whole sort: a 4,096-token chunk has 32,768 pairs, and
        // comparing them took milliseconds a layer.
        func precedes(_ a: PrefillTokenExpertPair, _ b: PrefillTokenExpertPair) -> Bool {
            (a.token, a.rank) < (b.token, b.rank)
        }
        let ordered = zip(pairs, pairs.dropFirst()).contains { precedes($1, $0) } ? pairs.sorted(by: precedes) : pairs
        var counts = try countByExpert(ordered, numExperts: numExperts)
        let experts = counts.indices.filter { counts[$0] > 0 }.sorted {
            guard let keys = expertSortKeys, keys[$0] != keys[$1] else { return $0 < $1 }
            return keys[$0] < keys[$1]
        }

        var groups: [PrefillMoEGroup] = []
        groups.reserveCapacity(experts.count)
        var start = 0
        for expert in experts {
            groups.append(PrefillMoEGroup(expert: UInt32(expert),
                                          pairStart: UInt32(start),
                                          pairCount: UInt32(counts[expert])))
            // From here `counts` holds each expert's next free slot.
            let count = counts[expert]
            counts[expert] = start
            start += count
        }
        var sortedPairs = ordered
        for pair in ordered {
            sortedPairs[counts[Int(pair.expert)]] = pair
            counts[Int(pair.expert)] += 1
        }

        var tiles: [PrefillMoETile] = []
        var groupStart = 0
        while groupStart < groups.count {
            let groupEnd = min(groups.count, groupStart + tileExpertCount)
            let first = groups[groupStart]
            let last = groups[groupEnd - 1]
            let pairStart = first.pairStart
            let pairEnd = last.pairStart + last.pairCount
            tiles.append(PrefillMoETile(groupStart: UInt32(groupStart),
                                        groupCount: UInt32(groupEnd - groupStart),
                                        pairStart: pairStart,
                                        pairCount: pairEnd - pairStart))
            groupStart = groupEnd
        }

        return PrefillMoEGroupedRoutes(sortedPairs: sortedPairs,
                                       groups: groups,
                                       tiles: tiles)
    }
}
