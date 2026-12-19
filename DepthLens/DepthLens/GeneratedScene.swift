//
//  GeneratedScene.swift
//  DepthLens
//
//  Step 6 Part B, stage (c): the whole pipeline inside the app.
//  bundled photo -> Core ML depth (DepthEstimator) -> mesh (DepthMesh, off the main
//  thread) -> RealityKit entity with the photo as an unlit texture.
//  ContentView shows the entity in the volume.
//

import CoreGraphics
import Foundation
import ImageIO
import Observation
import RealityKit
import simd

/// Reads a photo from the app bundle exactly as stored (no screen scaling).
nonisolated enum BundledPhoto {
    static let defaultName = "home_office"

    static func load(_ name: String = defaultName) -> CGImage? {
        guard let url = Bundle.main.url(forResource: name, withExtension: "png"),
              let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(source, 0, nil)
    }
}

/// The mesh in RealityKit's axes, ready to upload. Made off the main thread.
nonisolated struct RealityMeshData: Sendable {
    var positions: [SIMD3<Float>]
    var normals: [SIMD3<Float>]
    var uvs: [SIMD2<Float>]
    var indices: [UInt32]
    var boundsMin: SIMD3<Float>
    var boundsMax: SIMD3<Float>

    var center: SIMD3<Float> { (boundsMin + boundsMax) / 2 }
    var extents: SIMD3<Float> { boundsMax - boundsMin }

    /// Camera space (Z away from the camera) -> RealityKit (right-handed, the viewer
    /// looks down -Z). Same rule as src/mesh.py write_usdz: flip the sign of Z and
    /// KEEP the triangle order (the picture seen from the front is unchanged). The
    /// normals are computed after the flip so they agree with the winding.
    init(_ mesh: MeshData) {
        positions = mesh.positions.map { SIMD3($0.x, $0.y, -$0.z) }
        normals = DepthMesh.vertexNormals(positions: positions, indices: mesh.indices)
        uvs = mesh.uvs
        indices = mesh.indices
        boundsMin = positions.reduce(SIMD3(repeating: .infinity)) { simd_min($0, $1) }
        boundsMax = positions.reduce(SIMD3(repeating: -.infinity)) { simd_max($0, $1) }
    }
}

/// Runs the pipeline once and keeps the result for ContentView.
/// (@Observable: SwiftUI redraws when `state` or `entity` change.)
@Observable
final class GeneratedScene {
    enum State: Equatable {
        case idle
        case working(String)
        case ready
        case failed(String)
    }

    private(set) var state: State = .idle
    private(set) var entity: ModelEntity?
    private(set) var meshCenter: SIMD3<Float> = .zero
    private(set) var meshExtents: SIMD3<Float> = .one
    private(set) var statusText = ""

    #if targetEnvironment(simulator)
    private let device = "simulator-only"
    #else
    private let device = "device"
    #endif
    #if DEBUG
    private var timingLabel: String { device + ", Debug build" }
    #else
    private var timingLabel: String { device + ", Release build" }
    #endif

    /// Always US-English grouping (130,049), whatever the Mac's or headset's region is.
    private static func count(_ n: Int) -> String {
        n.formatted(.number.locale(Locale(identifier: "en_US")))
    }

    func buildIfNeeded() async {
        guard state == .idle else { return }
        do {
            state = .working("Loading photo…")
            guard let photo = BundledPhoto.load() else {
                throw DepthError.unexpectedModel("\(BundledPhoto.defaultName).png missing from the app bundle")
            }

            // 1. Depth from Core ML (the DepthEstimator actor works off the main thread).
            state = .working("Estimating depth with Core ML…")
            let clock = ContinuousClock()
            let estimator = try await DepthEstimator()
            var depthMap: DepthMap?
            let depthTime = try await clock.measure { depthMap = try await estimator.estimate(photo) }
            guard let depth = depthMap else { return }

            // 2. Mesh: pure maths, so Task.detached runs it away from the main thread.
            state = .working("Building the 3D mesh…")
            let (meshData, mesh, meshTime) = await Task.detached(priority: .userInitiated) {
                let clock = ContinuousClock()
                var built: (RealityMeshData, MeshData)?
                let time = clock.measure {
                    let z = DepthMesh.distances(from: depth.values)
                    let mesh = DepthMesh.build(distances: z, width: depth.width, height: depth.height)
                    built = (RealityMeshData(mesh), mesh)
                }
                return (built!.0, built!.1, time)
            }.value

            // 3. Upload to RealityKit: mesh + photo texture + unlit material.
            state = .working("Uploading to RealityKit…")
            entity = try await Self.makeEntity(meshData, photo: photo)
            meshCenter = meshData.center
            meshExtents = meshData.extents
            state = .ready

            let active = await estimator.activeComputeUnits
            let fellBack = await estimator.usedFallback
            let units = DepthEstimator.name(of: active)
                + (fellBack ? " (fallback from \(DepthEstimator.name(of: DepthEstimator.preferredComputeUnits)))" : "")
            statusText = "Depth \(ms(depthTime)) · mesh \(ms(meshTime)) (\(timingLabel)) · Core ML \(units)\n"
                + "\(Self.count(mesh.vertexCount)) vertices · \(Self.count(mesh.triangleCount)) triangles · "
                + String(format: "%.2f %% cut", mesh.cutPercent)
            print("[DepthLens] Generated scene ready: \(statusText)")
        } catch {
            state = .failed(error.localizedDescription)
            print("[DepthLens] Generated scene FAILED: \(error.localizedDescription)")
        }
    }

    /// Mesh + texture -> a RealityKit entity.
    private static func makeEntity(_ data: RealityMeshData, photo: CGImage) async throws -> ModelEntity {
        var descriptor = MeshDescriptor(name: "depthMesh")
        descriptor.positions = MeshBuffers.Positions(data.positions)
        descriptor.normals = MeshBuffers.Normals(data.normals)
        descriptor.textureCoordinates = MeshBuffers.TextureCoordinates(data.uvs)
        descriptor.primitives = .triangles(data.indices)
        let meshResource = try await MeshResource(from: [descriptor])

        // The photo already contains its own lighting, so show it "as is": an UNLIT
        // material ignores scene lights (like emissiveColor in the Python .usdz).
        let texture = try await TextureResource(
            image: photo, withName: "photo", options: .init(semantic: .color))
        var material = UnlitMaterial(texture: texture)
        material.faceCulling = .none  // double-sided, like the .usdz (doubleSided = true)

        let entity = ModelEntity(mesh: meshResource, materials: [material])
        entity.name = "generatedMesh"
        return entity
    }

    private func ms(_ d: Duration) -> String {
        let c = d.components
        return String(format: "%.0f ms", Double(c.seconds) * 1000 + Double(c.attoseconds) / 1e15)
    }
}
