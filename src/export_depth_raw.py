"""Step 6 Part B (b): export a depth map + Python's mesh results for the Swift tests.

Run it in the main environment:
    .venv/bin/python src/export_depth_raw.py

Why: to check that the Swift mesh code matches the Python reference, both must
start from EXACTLY the same depth map. This writes:

    DepthLens/DepthLensTests/Fixtures/home_office_depth_554x554.f32
        the depth map from src/depth.py as raw float32 numbers, little-endian,
        row by row (row 0 = top of the photo). No header: 554*554*4 bytes.
    DepthLens/DepthLensTests/Fixtures/home_office_mesh_reference.json
        what Python's build_grid_mesh makes from it (counts + a few sample values),
        which the Swift test compares against.
"""

import json
from pathlib import Path

import numpy as np

from mesh import MAX_DEPTH_JUMP, STRIDE, build_grid_mesh  # Step 3 code, reused as-is
from pointcloud import FAR, HFOV_DEG, NEAR, OUTPUTS_DIR, PROJECT_ROOT, depth_to_distance

DEPTH_NPY = OUTPUTS_DIR / "home_office_depth.npy"
FIXTURES = PROJECT_ROOT / "DepthLens" / "DepthLensTests" / "Fixtures"


def main() -> None:
    depth = np.load(DEPTH_NPY).astype(np.float32)
    height, width = depth.shape
    FIXTURES.mkdir(parents=True, exist_ok=True)

    raw_path = FIXTURES / f"home_office_depth_{width}x{height}.f32"
    depth.astype("<f4").tofile(raw_path)  # "<f4" = little-endian float32

    z = depth_to_distance(depth)
    mesh = build_grid_mesh(z)
    points, faces, uvs = mesh["points"], mesh["faces"], mesh["uvs"]
    reference = {
        "source": str(DEPTH_NPY.relative_to(PROJECT_ROOT)),
        "width": width,
        "height": height,
        "constants": {"near": NEAR, "far": FAR, "hfov_deg": HFOV_DEG,
                      "stride": STRIDE, "max_depth_jump": MAX_DEPTH_JUMP},
        "vertices": int(len(points)),
        "triangles": int(len(faces)),
        "total_triangles": int(mesh["total_triangles"]),
        "cut": int(mesh["cut"]),
        "distance_min": float(z.min()),
        "distance_max": float(z.max()),
        # A few exact samples so the test checks the maths, not only the counts.
        "first_points": points[:3].tolist(),
        "last_point": points[-1].tolist(),
        "points_sum": points.astype(np.float64).sum(axis=0).tolist(),
        "first_faces": faces[:3].tolist(),
        "last_face": faces[-1].tolist(),
        "first_uvs": uvs[:3].tolist(),
    }
    json_path = FIXTURES / "home_office_mesh_reference.json"
    json_path.write_text(json.dumps(reference, indent=2) + "\n")

    print(f"Saved {raw_path.relative_to(PROJECT_ROOT)} ({raw_path.stat().st_size:,} bytes)")
    print(f"Saved {json_path.relative_to(PROJECT_ROOT)}")
    print(f"Python mesh: {reference['vertices']:,} vertices, {reference['triangles']:,} triangles, "
          f"{reference['cut']:,} of {reference['total_triangles']:,} cut "
          f"({100 * reference['cut'] / reference['total_triangles']:.2f} %)")


if __name__ == "__main__":
    main()
