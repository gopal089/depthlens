//
//  DepthEstimatorTests.swift
//  DepthLensTests
//
//  Runs the real Core ML model (from the app bundle) on the bundled photo.
//  Checks the flat-output fallback: in the visionOS 27.3 simulator, .all returns
//  all zeros, so DepthEstimator must retry once with .cpuOnly and say so.
//

import CoreML
import Testing
@testable import DepthLens

struct DepthEstimatorTests {

    /// Python reference for the same int8 model (coremltools, CPU_ONLY, PIL bicubic resize):
    /// min 0.9761, max 5.0625, mean 1.9505. Swift resizes the photo differently, so we
    /// allow a 3 % difference (stage a measured about 0.5-0.7 %).
    private func expectCloseToPython(_ depth: DepthMap) {
        #expect(depth.width == 518 && depth.height == 518)
        #expect(abs(depth.min - 0.9761) / 0.9761 < 0.03, "min \(depth.min)")
        #expect(abs(depth.max - 5.0625) / 5.0625 < 0.03, "max \(depth.max)")
        #expect(abs(depth.mean - 1.9505) / 1.9505 < 0.03, "mean \(depth.mean)")
    }

    @Test func allComputeUnitsGiveRealDepthWithFallbackIfNeeded() async throws {
        let photo = try #require(BundledPhoto.load())
        let estimator = try await DepthEstimator(computeUnits: .all)
        let depth = try await estimator.estimate(photo)

        #expect(!depth.isFlat)
        expectCloseToPython(depth)

        let usedFallback = await estimator.usedFallback
        let active = await estimator.activeComputeUnits
        print("[DepthEstimatorTests] asked for .all -> used \(DepthEstimator.name(of: active)), fallback: \(usedFallback)")
        #if targetEnvironment(simulator)
        // Observed on the visionOS 27.3 simulator: .all gives all zeros. If a future
        // simulator fixes that, this expectation fails and should be revisited.
        #expect(usedFallback, "expected .all to give flat output in the simulator")
        #expect(active == .cpuOnly)
        #endif
    }

    @Test func cpuOnlyNeedsNoFallback() async throws {
        let photo = try #require(BundledPhoto.load())
        let estimator = try await DepthEstimator(computeUnits: .cpuOnly)
        let depth = try await estimator.estimate(photo)
        expectCloseToPython(depth)
        #expect(await estimator.usedFallback == false)
        #expect(await estimator.activeComputeUnits == .cpuOnly)
    }
}
