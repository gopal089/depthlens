"""Step 2 of DepthLens: turn a depth map into a colored 3D point cloud.

Usage:
    .venv/bin/python src/pointcloud.py                       # first photo in samples/
    .venv/bin/python src/pointcloud.py photo.png depth.npy   # explicit paths
    .venv/bin/python src/pointcloud.py --view                # also open an interactive viewer (needs open3d)

Outputs (in outputs/):
    <name>.ply                         the point cloud (x, y, z + color)
    <name>_front.png / _side.png / _top.png   quick matplotlib previews
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window needed
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ---- Assumptions (nothing here is measured from the real scene!) ----------
# The model gives RELATIVE depth ("this is nearer than that"), not meters.
# We map it onto an arbitrary distance range. Units are made up ("units").
NEAR = 1.0  # distance given to the nearest pixel in the photo
FAR = 5.0   # distance given to the farthest pixel in the photo

# We don't know the camera that took the photo, so we guess a typical
# phone-like horizontal field of view (how wide the camera "sees").
HFOV_DEG = 60.0
# ---------------------------------------------------------------------------

PREVIEW_POINTS = 40_000  # previews draw only a random sample (fast, still readable)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "samples"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def find_default_image() -> Path:
    """Return the first image in samples/ (alphabetical order)."""
    images = sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise SystemExit(f"No images found in {SAMPLES_DIR}. Add a .png or .jpg file.")
    return images[0]


def depth_to_distance(depth: np.ndarray) -> np.ndarray:
    """Convert the model's relative depth (bigger = nearer) to distances NEAR..FAR.

    Step 1: normalize to 0..1  (1 = nearest pixel, 0 = farthest pixel).
    Step 2: blend in INVERSE distance. The model's output behaves like
            "disparity" (~ 1/distance), so linear steps in 1/z are the
            natural fit. Then flip back with z = 1 / (1/z).
    """
    n = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    inverse_z = n / NEAR + (1.0 - n) / FAR  # n=1 -> 1/NEAR, n=0 -> 1/FAR
    return (1.0 / inverse_z).astype(np.float32)


def back_project(z: np.ndarray) -> np.ndarray:
    """Pinhole camera model: pixel (u, v) at distance z -> 3D point (X, Y, Z).

    Returns an (H*W, 3) float32 array in "camera space":
    X to the right, Y up, Z forward (away from the camera).
    """
    height, width = z.shape

    # Focal length in pixels from the horizontal field of view:
    # half the image width subtends half the field of view.
    focal = (width / 2.0) / np.tan(np.radians(HFOV_DEG) / 2.0)
    cx, cy = width / 2.0, height / 2.0  # assume the optical center = image center

    # u = column number, v = row number of every pixel (both shape H x W).
    u, v = np.meshgrid(np.arange(width), np.arange(height))

    x = (u - cx) * z / focal
    y = -(v - cy) * z / focal  # minus: image rows go DOWN, world "up" goes up
    return np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    """Write a binary PLY file by hand (no extra library needed).

    A PLY file = a short text header describing the columns, followed by the
    raw rows: float32 x, y, z then uint8 red, green, blue (15 bytes/point).
    """
    rows = np.empty(
        len(points),
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    rows["x"], rows["y"], rows["z"] = points[:, 0], points[:, 1], points[:, 2]
    rows["red"], rows["green"], rows["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        f.write(rows.tobytes())


def save_previews(points: np.ndarray, colors: np.ndarray, stem: str) -> list[Path]:
    """Save front / side / top 2D views of a random sample of the points."""
    rng = np.random.default_rng(0)  # fixed seed -> same preview every run
    pick = rng.choice(len(points), size=min(PREVIEW_POINTS, len(points)), replace=False)
    p, c = points[pick], colors[pick] / 255.0
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # (name, horizontal axis values, vertical axis values, axis labels)
    views = [
        ("front", x, y, "X (right)", "Y (up)"),
        ("side", z, y, "Z (away from camera)", "Y (up)"),
        ("top", x, z, "X (right)", "Z (away from camera)"),
    ]
    saved = []
    for name, h, v, h_label, v_label in views:
        fig, ax = plt.subplots(figsize=(6, 6), facecolor="#222222")
        ax.set_facecolor("#222222")
        ax.scatter(h, v, c=c, s=1.5, linewidths=0)
        ax.set_aspect("equal")
        ax.set_title(f"{name} view", color="white")
        ax.set_xlabel(h_label, color="white")
        ax.set_ylabel(v_label, color="white")
        ax.tick_params(colors="white")
        path = OUTPUTS_DIR / f"{stem}_{name}.png"
        fig.savefig(path, dpi=110, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        saved.append(path)
    return saved


def view_interactive(points: np.ndarray, colors: np.ndarray) -> None:
    """Open an interactive 3D window with open3d (optional dependency)."""
    try:
        import open3d as o3d
    except ImportError:
        print("--view needs open3d, which is not installed. Skipping the viewer.")
        return
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(colors / 255.0)
    o3d.visualization.draw_geometries([cloud])


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn a photo + depth map into a colored 3D point cloud.")
    parser.add_argument("image", nargs="?", type=Path, help="photo path (default: first image in samples/)")
    parser.add_argument("depth", nargs="?", type=Path, help="depth .npy path (default: outputs/<name>_depth.npy)")
    parser.add_argument("--view", action="store_true", help="open an interactive viewer (needs open3d)")
    args = parser.parse_args()

    image_path = args.image or find_default_image()
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")
    depth_path = args.depth or OUTPUTS_DIR / f"{image_path.stem}_depth.npy"
    if not depth_path.exists():
        raise SystemExit(f"Depth file not found: {depth_path}\nRun src/depth.py on the photo first.")

    start = time.perf_counter()

    image = np.asarray(Image.open(image_path).convert("RGB"))  # (H, W, 3) uint8
    depth = np.load(depth_path)                                # (H, W) float32
    if image.shape[:2] != depth.shape:
        raise SystemExit(f"Photo is {image.shape[:2]} but depth map is {depth.shape}; they must match.")

    z = depth_to_distance(depth)
    points = back_project(z)
    colors = image.reshape(-1, 3)  # same pixel order as the points

    OUTPUTS_DIR.mkdir(exist_ok=True)
    ply_path = OUTPUTS_DIR / f"{image_path.stem}.ply"
    write_ply(ply_path, points, colors)
    seconds = time.perf_counter() - start

    print(f"Points: {len(points):,}")
    print(f"Time (load + convert + write PLY): {seconds:.3f} s")
    print(f"Saved {ply_path.relative_to(PROJECT_ROOT)}")

    for path in save_previews(points, colors, image_path.stem):
        print(f"Saved {path.relative_to(PROJECT_ROOT)}")

    if args.view:
        view_interactive(points, colors)


if __name__ == "__main__":
    main()
