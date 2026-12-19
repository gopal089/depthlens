//
//  DepthMeshTests.swift
//  DepthLensTests
//
//  Checks the Swift mesh code (DepthMesh.swift) against the Python reference.
//  The fixtures come from src/export_depth_raw.py:
//    Fixtures/home_office_depth_554x554.f32       the 554x554 depth map, raw float32
//    Fixtures/home_office_mesh_reference.json     what Python's build_grid_mesh made from it
//

import Foundation
import simd
import Testing
@testable import DepthLens

/// Only used to find the test bundle (where the fixture files are copied).
private final class FixtureToken {}

private struct PythonReference: Decodable {
    let width: Int
    let height: Int
    let vertices: Int
    let triangles: Int
    let total_triangles: Int
    let cut: Int
    let distance_min: Float
    let distance_max: Float
    let first_points: [[Float]]
    let last_point: [Float]
    let points_sum: [Double]
    let first_faces: [[UInt32]]
    let last_face: [UInt32]
    let first_uvs: [[Float]]
}

private func fixtureURL(_ name: String, _ ext: String) throws -> URL {
    try #require(Bundle(for: FixtureToken.self).url(forResource: name, withExtension: ext),
                 "fixture \(name).\(ext) missing; run src/export_depth_raw.py")
}

private func loadReference() throws -> PythonReference {
    let data = try Data(contentsOf: fixtureURL("home_office_mesh_reference", "json"))
    return try JSONDecoder().decode(PythonReference.self, from: data)
}

/// Raw little-endian float32, row by row.
private func loadDepth(width: Int, height: Int) throws -> [Float] {
    let data = try Data(contentsOf: fixtureURL("home_office_depth_\(width)x\(height)", "f32"))
    #expect(data.count == width * height * 4)
    return data.withUnsafeBytes { raw in
        (0..<(width * height)).map { Float(bitPattern: UInt32(littleEndian: raw.load(fromByteOffset: $0 * 4, as: UInt32.self))) }
    }
}

struct DepthMeshTests {

    @Test func constantsMatchPython() {
        #expect(DepthMesh.near == 1.0)
        #expect(DepthMesh.far == 5.0)
        #expect(DepthMesh.hfovDegrees == 60)
        #expect(DepthMesh.stride == 2)
        #expect(DepthMesh.maxDepthJump == 0.15)
    }

    /// The main comparison: same 554x554 depth map in, same mesh out.
    @Test func meshMatchesPythonOnSameDepthMap() throws {
        let ref = try loadReference()
        let depth = try loadDepth(width: ref.width, height: ref.height)
        let z = DepthMesh.distances(from: depth)
        #expect(abs(z.min()! - ref.distance_min) < 1e-5)
        #expect(abs(z.max()! - ref.distance_max) < 1e-5)

        let mesh = DepthMesh.build(distances: z, width: ref.width, height: ref.height)
        print("[DepthMeshTests] Swift : \(mesh.vertexCount) vertices, \(mesh.triangleCount) triangles, "
              + "\(mesh.cutTriangles) of \(mesh.totalTriangles) cut (\(String(format: "%.2f", mesh.cutPercent)) %)")
        print("[DepthMeshTests] Python: \(ref.vertices) vertices, \(ref.triangles) triangles, "
              + "\(ref.cut) of \(ref.total_triangles) cut")

        // Counts must match exactly.
        #expect(mesh.vertexCount == ref.vertices)
        #expect(mesh.triangleCount == ref.triangles)
        #expect(mesh.totalTriangles == ref.total_triangles)
        #expect(mesh.cutTriangles == ref.cut)

        // Same triangles in the same order.
        for (k, face) in ref.first_faces.enumerated() {
            #expect(Array(mesh.indices[(k * 3)..<(k * 3 + 3)]) == face)
        }
        #expect(Array(mesh.indices.suffix(3)) == ref.last_face)

        // Same 3D points and UVs (tiny tolerance: float32 rounding).
        for (k, p) in ref.first_points.enumerated() {
            #expect(simd_distance(mesh.positions[k], SIMD3(p[0], p[1], p[2])) < 1e-5)
        }
        let last = ref.last_point
        #expect(simd_distance(mesh.positions.last!, SIMD3(last[0], last[1], last[2])) < 1e-5)
        for (k, uv) in ref.first_uvs.enumerated() {
            #expect(simd_distance(mesh.uvs[k], SIMD2(uv[0], uv[1])) < 1e-6)
        }
        var sum = SIMD3<Double>.zero
        for p in mesh.positions { sum += SIMD3<Double>(Double(p.x), Double(p.y), Double(p.z)) }
        for axis in 0..<3 {
            #expect(abs(sum[axis] - ref.points_sum[axis]) < 1e-2,
                    "sum of all points, axis \(axis): Swift \(sum[axis]) vs Python \(ref.points_sum[axis])")
        }
    }

    /// A flat wall: nothing should be cut. A 6x6 map with stride 2 keeps a 3x3 grid
    /// -> 2*2 squares * 2 = 8 triangles, 9 vertices.
    @Test func flatDepthCutsNothing() {
        let mesh = DepthMesh.build(distances: [Float](repeating: 2, count: 36), width: 6, height: 6)
        #expect(mesh.vertexCount == 9)
        #expect(mesh.triangleCount == 8)
        #expect(mesh.cutTriangles == 0)
    }

    /// A step from 1 m to 3 m (a 200 % jump): every triangle touching the step is cut.
    @Test func bigDepthJumpIsCut() {
        // Left half (columns 0..2) at distance 1, right half (3..5) at 3.
        let z = (0..<36).map { Float($0 % 6 < 3 ? 1 : 3) }
        let mesh = DepthMesh.build(distances: z, width: 6, height: 6)
        // Kept columns 0, 2, 4 -> 1, 1, 3: the squares between columns 2 and 4 cross the step.
        #expect(mesh.cutTriangles == 4)
        #expect(mesh.triangleCount == 4)
    }

    /// Normals of a flat wall facing the camera point toward the viewer after the
    /// RealityKit flip (Z -> -Z): +Z in RealityKit is toward the person.
    @Test func normalsFaceTheViewerAfterFlip() {
        let mesh = DepthMesh.build(distances: [Float](repeating: 2, count: 36), width: 6, height: 6)
        let flipped = mesh.positions.map { SIMD3($0.x, $0.y, -$0.z) }
        let normals = DepthMesh.vertexNormals(positions: flipped, indices: mesh.indices)
        for n in normals { #expect(n.z > 0.99) }
    }
}
