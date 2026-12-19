//
//  DepthSelfCheck.swift
//  DepthLens
//
//  Step 6 Part B, stages (a)+(b): load the bundled photo, run the Core ML depth model
//  on it, build the mesh, and PRINT the results (Xcode console) next to Python.
//  Nothing is drawn yet; that comes in stage (c).
//

import CoreGraphics
import CoreML
import Foundation
import ImageIO  // reads image files into a CGImage, pixel for pixel

nonisolated enum DepthSelfCheck {
    static let photoName = "home_office"
    static let timedRuns = 5

    /// Python reference: the SAME int8 model run with coremltools on the Mac,
    /// CPU_ONLY (closest to the simulator), photo resized with PIL bicubic.
    static let pythonReference = "min 0.9761  max 5.0625  mean 1.9505  center 1.1143  top-left 3.9961"

    #if targetEnvironment(simulator)
    static let timingLabel = "SIMULATOR-ONLY (Mac CPU; not a headset timing)"
    #else
    static let timingLabel = "device"
    #endif

    static func run() async {
        log("---- Depth self-check (stage a) ----")
        do {
            guard let photo = loadBundledPhoto() else {
                log("ERROR: \(photoName).png not found in the app bundle")
                return
            }
            log("Photo: \(photoName).png, \(photo.width)x\(photo.height)")

            let clock = ContinuousClock()

            // 1. Load the model (Core ML prepares it for the chip here).
            let units = DepthEstimator.recommendedComputeUnits
            var estimator: DepthEstimator?
            let loadTime = try await clock.measure {
                estimator = try await DepthEstimator(computeUnits: units)
            }
            guard let estimator else { return }
            let size = await estimator.inputSize
            log("Model loaded (computeUnits \(name(of: units))), input \(size.width)x\(size.height): "
                + "\(ms(loadTime)) [\(timingLabel)]")

            // 2. First prediction: includes one-time setup, so it is reported apart.
            var depth: DepthMap?
            let firstTime = try await clock.measure { depth = try await estimator.estimate(photo) }
            guard let depth else { return }

            // 3. Warmed-up speed: median of a few more predictions.
            var times: [Duration] = []
            for _ in 0..<timedRuns {
                times.append(try await clock.measure { _ = try await estimator.estimate(photo) })
            }
            let median = times.sorted()[timedRuns / 2]

            // 4. Report.
            let center = depth.value(row: depth.height / 2, col: depth.width / 2)
            let topLeft = depth.value(row: 0, col: 0)
            log("Depth map: \(depth.width)x\(depth.height), read as Float16 -> Float")
            log("Swift : " + String(format: "min %.4f  max %.4f  mean %.4f  center %.4f  top-left %.4f",
                                    depth.min, depth.max, depth.mean, center, topLeft))
            log("Python: \(pythonReference)")
            log("First prediction: \(ms(firstTime)) [\(timingLabel)]")
            log("Median of \(timedRuns) more: \(ms(median)) [\(timingLabel)]")

            // 5. Stage (b): build the mesh from the app's own 518x518 depth map.
            //    Task.detached always runs away from the main thread.
            let (mesh, meshTime, onMain) = await Task.detached(priority: .userInitiated) {
                let clock = ContinuousClock()
                var built: MeshData?
                let time = clock.measure {
                    let z = DepthMesh.distances(from: depth.values)
                    built = DepthMesh.build(distances: z, width: depth.width, height: depth.height)
                }
                return (built!, time, pthread_main_np() != 0)
            }.value
            log("Mesh from app depth (\(depth.width)x\(depth.height)): \(mesh.vertexCount) vertices, "
                + "\(mesh.triangleCount) triangles, \(mesh.cutTriangles) of \(mesh.totalTriangles) cut "
                + String(format: "(%.2f %%)", mesh.cutPercent))
            log("Mesh built in \(ms(meshTime)), on main thread: \(onMain) [\(timingLabel)]")
        } catch {
            log("ERROR: \(error.localizedDescription)")
        }
        log("---- end of self-check ----")
    }

    /// Reads the photo from the app bundle exactly as stored (no screen scaling).
    static func loadBundledPhoto() -> CGImage? {
        guard let url = Bundle.main.url(forResource: photoName, withExtension: "png"),
              let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(source, 0, nil)
    }

    private static func name(of units: MLComputeUnits) -> String {
        switch units {
        case .cpuOnly: return ".cpuOnly"
        case .cpuAndGPU: return ".cpuAndGPU"
        case .cpuAndNeuralEngine: return ".cpuAndNeuralEngine"
        case .all: return ".all"
        @unknown default: return "unknown"
        }
    }

    private static func ms(_ d: Duration) -> String {
        let c = d.components
        let milliseconds = Double(c.seconds) * 1000 + Double(c.attoseconds) / 1e15
        return String(format: "%.1f ms", milliseconds)
    }

    private static func log(_ message: String) {
        print("[DepthLens] \(message)")
    }
}
