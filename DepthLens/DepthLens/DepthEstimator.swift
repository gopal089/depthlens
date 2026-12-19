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

    /// The value at one pixel (row 0 = top of the photo).
    func value(row: Int, col: Int) -> Float { values[row * width + col] }
}

nonisolated enum DepthError: LocalizedError {
    case modelNotInBundle
    case unexpectedModel(String)
    case flatOutput(Float)

    var errorDescription: String? {
        switch self {
        case .flatOutput(let value):
            return "The model returned the same depth (\(value)) for every pixel. "
                + "This happened in the simulator with GPU compute units; try .cpuOnly."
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

    /// Which chips Core ML may use.
    /// - Simulator: CPU only. Tested on the visionOS 27.3 simulator: .cpuOnly and
    ///   .cpuAndNeuralEngine gave correct depth, but .cpuAndGPU and .all returned
    ///   ALL ZEROS (the simulator's GPU path). The simulator has no Neural Engine.
    /// - Headset: .all, so Core ML can use the Neural Engine. Not yet tested on a
    ///   device; the flat-output check in `estimate` would catch the same failure.
    static var recommendedComputeUnits: MLComputeUnits {
        #if targetEnvironment(simulator)
        return .cpuOnly
        #else
        return .all
        #endif
    }

    private let model: MLModel
    private let imageConstraint: MLImageConstraint  // the size/format the model wants

    /// Loads the model. Xcode compiles the .mlpackage into a .mlmodelc folder
    /// inside the app; we load that compiled version.
    init(computeUnits: MLComputeUnits = DepthEstimator.recommendedComputeUnits) async throws {
        guard let url = Bundle.main.url(forResource: Self.modelName, withExtension: "mlmodelc") else {
            throw DepthError.modelNotInBundle
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        model = try await MLModel.load(contentsOf: url, configuration: configuration)

        guard let constraint = model.modelDescription.inputDescriptionsByName["image"]?.imageConstraint else {
            throw DepthError.unexpectedModel("no image input called \"image\"")
        }
        imageConstraint = constraint
    }

    /// The model's input size (518 x 518).
    var inputSize: (width: Int, height: Int) {
        (imageConstraint.pixelsWide, imageConstraint.pixelsHigh)
    }

    /// Photo in, depth map out.
    func estimate(_ image: CGImage) async throws -> DepthMap {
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
        let depth = DepthMap(
            width: shaped.shape[2],
            height: shaped.shape[1],
            values: shaped.scalars.map { Float($0) }
        )

        // 5. Safety check: a real photo never gives the same depth everywhere. In the
        //    visionOS simulator the GPU path returned all zeros (see
        //    `recommendedComputeUnits`); refuse such output instead of passing it on.
        guard depth.max > depth.min else {
            throw DepthError.flatOutput(depth.min)
        }
        return depth
    }
}
