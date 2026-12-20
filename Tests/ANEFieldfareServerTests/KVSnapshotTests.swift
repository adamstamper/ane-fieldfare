import Darwin
import Foundation
import Metal
import Testing
@testable import ANEFieldfareHotpath
@testable import ANEFieldfareServerCore

@Suite struct KVSnapshotTests {
    @Test func roundTripsFullAndWrappedSWALayers() throws {
        let ctx = try MetalContext()
        let config = ArchConfig.gemma4_26B_A4B
        // SWA ring capacity = slidingWindow (1024) + maxPrefillChunkTokens (128) = 1152.
        // Advancing to 1400 wraps every SWA ring while full layers stay linear.
        let kv = try KVCacheManager(device: ctx.device, config: config,
                                    maxContext: 2048, maxPrefillChunkTokens: 128)
        let targetPos = 1400
        kv.advance(by: targetPos)
        kv.rewind(to: 1350)

        // Stamp distinct sentinel bytes into K and V for a SWA layer (0) and a full layer (5).
        let probeLayers = [0, 5]
        func activeBytes(layer: Int) -> Int {
            let cap = kv.ringCapacity(layer: layer)
            let rows = cap > 0 ? min(kv.highWaterPosition, cap) : kv.highWaterPosition
            let stride = kv.kRange(layer: layer, start: 0, count: 1).stride
            return rows * stride
        }
        var expectedK: [Int: [UInt8]] = [:]
        var expectedV: [Int: [UInt8]] = [:]
        for layer in probeLayers {
            let bytes = activeBytes(layer: layer)
            var kData = [UInt8](repeating: 0, count: bytes)
            var vData = [UInt8](repeating: 0, count: bytes)
            for idx in stride(from: 0, to: bytes, by: 257) {
                kData[idx] = UInt8((layer * 31 + idx) & 0xFF)
                vData[idx] = UInt8((layer * 17 + idx + 1) & 0xFF)
            }
            kData.withUnsafeBytes { src in
                _ = unsafe memcpy(kv.keyBuffer(layer: layer).contents(), src.baseAddress!, bytes)
            }
            vData.withUnsafeBytes { src in
                _ = unsafe memcpy(kv.valueBuffer(layer: layer).contents(), src.baseAddress!, bytes)
            }
            expectedK[layer] = kData
            expectedV[layer] = vData
        }

        let tmpURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("kv-snapshot-test-\(UUID().uuidString).kv")
        defer { try? FileManager.default.removeItem(at: tmpURL) }

        let wfd = unsafe open(tmpURL.path, O_CREAT | O_TRUNC | O_WRONLY, 0o600)
        #expect(wfd >= 0)
        let written = try kv.writeSnapshot(to: wfd)
        close(wfd)
        #expect(written > 0)

        // Clobber the live cache before restoring.
        kv.reset()
        kv.advance(by: 50)
        for layer in probeLayers {
            let stride = kv.kRange(layer: layer, start: 0, count: 1).stride
            unsafe memset(kv.keyBuffer(layer: layer).contents(), 0xAA, stride * 16)
            unsafe memset(kv.valueBuffer(layer: layer).contents(), 0x55, stride * 16)
        }

        let rfd = unsafe open(tmpURL.path, O_RDONLY)
        #expect(rfd >= 0)
        try kv.readSnapshot(from: rfd)
        close(rfd)

        #expect(kv.position == 1350)
        #expect(kv.highWaterPosition == 1400)
        for layer in probeLayers {
            let bytes = activeBytes(layer: layer)
            var actualK = [UInt8](repeating: 0, count: bytes)
            var actualV = [UInt8](repeating: 0, count: bytes)
            actualK.withUnsafeMutableBytes { dst in
                _ = unsafe memcpy(dst.baseAddress!, kv.keyBuffer(layer: layer).contents(), bytes)
            }
            actualV.withUnsafeMutableBytes { dst in
                _ = unsafe memcpy(dst.baseAddress!, kv.valueBuffer(layer: layer).contents(), bytes)
            }
            #expect(actualK == expectedK[layer])
            #expect(actualV == expectedV[layer])
        }

        // Rewind still respects the restored highWaterPosition and maxRewindTokens (128).
        kv.rewind(to: 1300)
        #expect(kv.position == 1300)
    }

    @Test func rejectsTruncatedSnapshot() throws {
        let ctx = try MetalContext()
        let kv = try KVCacheManager(device: ctx.device, config: .gemma4_26B_A4B,
                                    maxContext: 256, maxPrefillChunkTokens: 64)
        let tmpURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("kv-snapshot-trunc-\(UUID().uuidString).kv")
        defer { try? FileManager.default.removeItem(at: tmpURL) }
        try Data([0x01, 0x02, 0x03]).write(to: tmpURL)

        let rfd = unsafe open(tmpURL.path, O_RDONLY)
        #expect(rfd >= 0)
        defer { close(rfd) }
        #expect(throws: KVSnapshotError.self) {
            try kv.readSnapshot(from: rfd)
        }
    }

    @Test func commonPrefixLength() {
        #expect(KVSnapshotStore.commonPrefixLength([1, 2, 3, 4], [1, 2, 9]) == 2)
        #expect(KVSnapshotStore.commonPrefixLength([], [1, 2]) == 0)
        #expect(KVSnapshotStore.commonPrefixLength([5, 6], [5, 6]) == 2)
    }
}
