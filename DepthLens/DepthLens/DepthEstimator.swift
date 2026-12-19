//
//  DepthEstimator.swift
//  DepthLens
//
//  Runs the Core ML depth model (Depth Anything V2 Small, int8 weights) on a photo
//  and returns a grid of relative depth values. The Swift twin of src/depth.py.
//
//  The model (CoreML/DepthAnythingV2Small.mlpackage) was made by
//  src/convert_coreml.py: input "image" = 518x518 RGB (normalisation is built in),
//  output "depth" = Float16 array of shape (1, 518, 518), bigger = nearer.
//

import CoreGraphics  // CGImage: the photo's pixels
import CoreML        // MLModel: loads and runs the model
import Foundation    // Bundle, URL
import Vision        // only for VNImageCropAndScaleOption (how the photo is resized)

/// The model's answer for one photo: `values[row * width + col]`, bigger = nearer.
/// Relative depth: no unit, only "nearer / farther" (see src/pointcloud.py).
nonisolated struct DepthMap: Sendable {
    let width: Int
    let height: Int
    let values: [Float]

    var min: Float { values.min() ?? 0 }
    var max: Float { values.max() ?? 0 }
    var mean: Float { values.isEmpty ? 0 : values.reduce(0, +) / Float(values.count) }

    /// True when every value is the same (for example all zeros): never a real photo.
    var isFlat: Bool { !(max > min) }

    /// The value at one pixel (row 0 = top of the photo).
    func value(row: Int, col: Int) -> Float { values[row * width + col] }
}

nonisolated enum DepthError: LocalizedError {
    case modelNotInBundle
    case unexpectedModel(String)
    case flatOutput(value: Float, computeUnits: String)

    var errorDescription: String? {
        switch self {
        case .flatOutput(let value, let units):
            return "The model returned the same depth (\(value)) for every pixel, "
                + "even with \(units)."
        case .modelNotInBundle:
            return "DepthAnythingV2Small.mlmodelc is missing from the app bundle."
        case .unexpectedModel(let detail):
            return "The model does not look as expected: \(detail)"
        }
    }
}

/// An `actor` does its work away from the main thread, one job at a time, so a
/// slow prediction never freezes the UI.
actor DepthEstimator {
    static let modelName = "DepthAnythingV2Small"

    /// The setting we ask for first: .all lets Core ML pick CPU, GPU or Neural Engine.
    /// The same on the simulator and the headset, so both run the same code path.
    static let preferredComputeUnits: MLComputeUnits = .all

    /// Tested on the visionOS 27.3 simulator: .cpuOnly and .cpuAndNeuralEngine gave
    /// correct depth, but .cpuAndGPU and .all returned ALL ZEROS (the simulator's GPU
    /// path). So when the output is flat, `estimate` reloads the model with .cpuOnly
    /// and tries once more. On a headset .all is expected to work (not yet tested).
    static let fallbackComputeUnits: MLComputeUnits = .cpuOnly

    private var model: MLModel
    private let imageConstraint: MLImageConstraint  // the size/format the model wants

    /// Which setting produced the last result (changes to .cpuOnly after a fallback).
    private(set) var activeComputeUnits: MLComputeUnits
    /// True once `estimate` has switched to `fallbackComputeUnits`.
    private(set) var usedFallback = false

    /// Loads the model. Xcode compiles the .mlpackage into a .mlmodelc folder
    /// inside the app; we load that compiled version.
    init(computeUnits: MLComputeUnits = DepthEstimator.preferredComputeUnits) async throws {
        model = try await Self.loadModel(computeUnits)
        activeComputeUnits = computeUnits
        guard let constraint = model.modelDescription.inputDescriptionsByName["image"]?.imageConstraint else {
            throw DepthError.unexpectedModel("no image input called \"image\"")
        }
        imageConstraint = constraint
    }

    private static func loadModel(_ computeUnits: MLComputeUnits) async throws -> MLModel {
        guard let url = Bundle.main.url(forResource: modelName, withExtension: "mlmodelc") else {
            throw DepthError.modelNotInBundle
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        return try await MLModel.load(contentsOf: url, configuration: configuration)
    }

    /// The model's input size (518 x 518).
    var inputSize: (width: Int, height: Int) {
        (imageConstraint.pixelsWide, imageConstraint.pixelsHigh)
    }

    /// Photo in, depth map out. If the output is flat (all the same value), retry
    /// ONCE with .cpuOnly and remember that, instead of failing straight away.
    func estimate(_ image: CGImage) async throws -> DepthMap {
        let depth = try await predict(image)
        guard depth.isFlat else { return depth }

        let tried = Self.name(of: activeComputeUnits)
        guard activeComputeUnits != Self.fallbackComputeUnits else {
            throw DepthError.flatOutput(value: depth.min, computeUnits: tried)
        }
        print("[DepthLens] Core ML output was flat (all \(depth.min)) with \(tried); "
              + "retrying once with \(Self.name(of: Self.fallbackComputeUnits))")
        model = try await Self.loadModel(Self.fallbackComputeUnits)
        activeComputeUnits = Self.fallbackComputeUnits
        usedFallback = true

        let retry = try await predict(image)
        guard !retry.isFlat else {
            throw DepthError.flatOutput(value: retry.min, computeUnits: Self.name(of: activeComputeUnits))
        }
        print("[DepthLens] Fallback worked: using \(Self.name(of: activeComputeUnits)) from now on")
        return retry
    }

    /// One prediction with the current model.
    private func predict(_ image: CGImage) async throws -> DepthMap {
        // 1. Turn the photo into the model's input. Core ML resizes it to 518x518;
        //    .scaleFill = stretch to fill (like Python's plain resize, no cropping).
        let input = try MLFeatureValue(
            cgImage: image,
            constraint: imageConstraint,
            options: [.cropAndScale: VNImageCropAndScaleOption.scaleFill.rawValue]
        )
        let provider = try MLDictionaryFeatureProvider(dictionary: ["image": input])

        // 2. Run the model.
        let output = try await model.prediction(from: provider)

        // 3. Read the "depth" output. We expect Float16 (what the converted model
        //    declares) and check it, instead of assuming.
        guard let array = output.featureValue(for: "depth")?.multiArrayValue else {
            throw DepthError.unexpectedModel("no \"depth\" output")
        }
        guard array.dataType == .float16 else {
            throw DepthError.unexpectedModel("depth is \(array.dataType.rawValue), expected Float16")
        }
        let shaped = MLShapedArray<Float16>(array)  // shape [1, 518, 518]
        guard shaped.shape.count == 3 else {
            throw DepthError.unexpectedModel("depth shape \(shaped.shape)")
        }

        // 4. Float16 -> Float, so later maths (distance, 3D points) uses 32-bit floats.
        return DepthMap(
            width: shaped.shape[2],
            height: shaped.shape[1],
            values: shaped.scalars.map { Float($0) }
        )
    }

    /// Readable name for logs and the on-screen caption.
    nonisolated static func name(of units: MLComputeUnits) -> String {
        switch units {
        case .cpuOnly: return ".cpuOnly"
        case .cpuAndGPU: return ".cpuAndGPU"
        case .cpuAndNeuralEngine: return ".cpuAndNeuralEngine"
        case .all: return ".all"
        @unknown default: return "unknown"
        }
    }
}
