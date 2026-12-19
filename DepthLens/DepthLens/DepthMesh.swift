//
//  DepthMesh.swift
//  DepthLens
//
//  Depth map -> distances -> 3D points -> triangle mesh. A line-by-line Swift port
//  of the Python reference (src/pointcloud.py: depth_to_distance, back_project;
//  src/mesh.py: build_grid_mesh, vertex_normals), with the SAME constants, so the
//  two can be compared exactly (see DepthLensTests/DepthMeshTests.swift).
//
//  Pure maths, no UI and no RealityKit: easy to test, and safe to run off the
//  main thread.
//

import Foundation
import simd  // SIMD3<Float> / SIMD2<Float>: small fixed-size vectors (x, y, z)

/// The finished mesh, in CAMERA SPACE like Python: X right, Y up, Z forward (away
/// from the camera). Converting to RealityKit's axes happens when it is displayed.
nonisolated struct MeshData: Sendable {
    var positions: [SIMD3<Float>]  // one 3D point per vertex
    var uvs: [SIMD2<Float>]        // where in the photo each vertex is (0..1), v = 0 at the bottom
    var indices: [UInt32]          // 3 vertex numbers per triangle, counter-clockwise seen from the camera
    var totalTriangles: Int        // triangles in the full grid, before cutting
    var cutTriangles: Int          // triangles removed because they crossed a depth jump

    var vertexCount: Int { positions.count }
    var triangleCount: Int { indices.count / 3 }
    var cutPercent: Double { totalTriangles == 0 ? 0 : 100 * Double(cutTriangles) / Double(totalTriangles) }
}

nonisolated enum DepthMesh {
    // ---- The same constants as the Python reference ----------------------------
    static let near: Float = 1.0          // pointcloud.py NEAR: distance of the nearest pixel
    static let far: Float = 5.0           // pointcloud.py FAR: distance of the farthest pixel
    static let hfovDegrees: Double = 60   // pointcloud.py HFOV_DEG: assumed horizontal field of view
    static let stride = 2                 // mesh.py STRIDE: keep every 2nd pixel in each direction
    static let maxDepthJump: Float = 0.15 // mesh.py MAX_DEPTH_JUMP: cut triangles across > 15 % jumps
    // ----------------------------------------------------------------------------

    /// Relative depth (bigger = nearer) -> distances NEAR..FAR.
    /// Python: depth_to_distance. Normalise to 0..1, blend in INVERSE distance
    /// (the model's output behaves like 1/distance), then flip back with 1/x.
    static func distances(from depth: [Float]) -> [Float] {
        guard let lo = depth.min(), let hi = depth.max() else { return [] }
        let range = hi - lo + Float(1e-8)        // + tiny number: never divide by 0
        return depth.map { d in
            let n = (d - lo) / range               // 1 = nearest pixel, 0 = farthest
            let inverseZ = n / near + (1 - n) / far
            return 1 / inverseZ
        }
    }

    /// Distances (width x height, row by row) -> triangle mesh.
    /// Python: build_grid_mesh (with back_project inside).
    static func build(distances z: [Float], width: Int, height: Int,
                      stride: Int = DepthMesh.stride,
                      maxJump: Float = DepthMesh.maxDepthJump) -> MeshData {
        precondition(z.count == width * height, "distance map must be width*height values")

        // 1) Pinhole camera: focal length in pixels from the field of view; the
        //    optical centre is assumed to be the image centre. Computed in Double
        //    like Python (which works in float64 here) and stored as Float at the end.
        let focal = (Double(width) / 2) / tan(hfovDegrees * (.pi / 180) / 2)  // np.radians = deg * (pi/180)
        let cx = Double(width) / 2, cy = Double(height) / 2

        // Keep every `stride`-th pixel: rows 0, 2, 4 ... and columns 0, 2, 4 ...
        let rows = Array(Swift.stride(from: 0, to: height, by: stride))
        let cols = Array(Swift.stride(from: 0, to: width, by: stride))
        let h = rows.count, w = cols.count

        // One 3D point per kept pixel (u = column, v = row).
        var gridPoints = [SIMD3<Float>](repeating: .zero, count: h * w)
        for (i, v) in rows.enumerated() {
            for (j, u) in cols.enumerated() {
                let zf = z[v * width + u]
                let zd = Double(zf)
                let x = (Double(u) - cx) * zd / focal
                let y = -(Double(v) - cy) * zd / focal  // minus: image rows go DOWN, "up" goes up
                gridPoints[i * w + j] = SIMD3(Float(x), Float(y), zf)
            }
        }

        // 2) Two triangles per 2x2 square of kept pixels. Same order as Python:
        //    first every (top-left, bottom-left, top-right) triangle, then every
        //    (top-right, bottom-left, bottom-right) one. Counter-clockwise when seen
        //    from the camera = the front side faces the viewer.
        var candidates: [SIMD3<Int32>] = []
        candidates.reserveCapacity(2 * (h - 1) * (w - 1))
        for half in 0..<2 {
            for i in 0..<(h - 1) {
                for j in 0..<(w - 1) {
                    let tl = Int32(i * w + j), tr = tl + 1
                    let bl = Int32((i + 1) * w + j), br = bl + 1
                    candidates.append(half == 0 ? SIMD3(tl, bl, tr) : SIMD3(tr, bl, br))
                }
            }
        }
        let totalTriangles = candidates.count

        // 3) Cut triangles that straddle a big depth jump:
        //    |z_a - z_b| / min(z_a, z_b) > maxJump along any edge.
        func jump(_ p: Float, _ q: Float) -> Float { abs(p - q) / min(p, q) }
        let kept = candidates.filter { t in
            let za = gridPoints[Int(t.x)].z, zb = gridPoints[Int(t.y)].z, zc = gridPoints[Int(t.z)].z
            let worst = max(max(jump(za, zb), jump(zb, zc)), jump(zc, za))
            return worst <= maxJump
        }

        // 4) Drop vertices no triangle uses anymore, and renumber the rest in their
        //    original order (Python does this with np.unique).
        var used = [Bool](repeating: false, count: h * w)
        for t in kept { used[Int(t.x)] = true; used[Int(t.y)] = true; used[Int(t.z)] = true }
        var newIndex = [UInt32](repeating: 0, count: h * w)
        var positions: [SIMD3<Float>] = []
        var uvs: [SIMD2<Float>] = []
        for k in 0..<(h * w) where used[k] {
            newIndex[k] = UInt32(positions.count)
            positions.append(gridPoints[k])
            // 5) UV = where in the photo this vertex lives (0..1). v is flipped because
            //    image rows count from the top but texture v counts from the bottom.
            let row = rows[k / w], col = cols[k % w]
            uvs.append(SIMD2(Float(Double(col) / Double(width)),
                             Float(1 - Double(row) / Double(height))))
        }
        var indices: [UInt32] = []
        indices.reserveCapacity(kept.count * 3)
        for t in kept {
            indices += [newIndex[Int(t.x)], newIndex[Int(t.y)], newIndex[Int(t.z)]]
        }

        return MeshData(positions: positions, uvs: uvs, indices: indices,
                        totalTriangles: totalTriangles, cutTriangles: totalTriangles - kept.count)
    }

    /// Smooth normals: add up the normals of the triangles touching each vertex.
    /// Python: vertex_normals. Pass the FINAL positions (after any axis flip), so the
    /// normals agree with the winding (counter-clockwise -> normal toward the viewer).
    static func vertexNormals(positions: [SIMD3<Float>], indices: [UInt32]) -> [SIMD3<Float>] {
        var normals = [SIMD3<Float>](repeating: .zero, count: positions.count)
        for t in Swift.stride(from: 0, to: indices.count, by: 3) {
            let a = Int(indices[t]), b = Int(indices[t + 1]), c = Int(indices[t + 2])
            // Length ~ triangle area, so big triangles count more.
            let faceNormal = simd_cross(positions[b] - positions[a], positions[c] - positions[a])
            normals[a] += faceNormal; normals[b] += faceNormal; normals[c] += faceNormal
        }
        return normals.map { n in
            let length = simd_length(n)
            return n / Swift.max(length, 1e-12)
        }
    }
}
