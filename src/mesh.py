"""Step 3 of DepthLens: turn the depth map into a textured 3D mesh and export a .usdz.

Usage:
    .venv/bin/python src/mesh.py                       # first photo in samples/
    .venv/bin/python src/mesh.py photo.png depth.npy   # explicit paths

Outputs (in outputs/):
    <name>.usdz                 the textured mesh (opens in Quick Look / visionOS)
    <name>_mesh_preview.png     a quick 2D picture of the mesh (front + turned 30 degrees)

The depth -> distance conversion and the pinhole back-projection are NOT
repeated here: they are imported from pointcloud.py (Step 2).
"""

import argparse
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils, Vt

from pointcloud import (  # Step 2 code, reused as-is
    OUTPUTS_DIR,
    PROJECT_ROOT,
    back_project,
    depth_to_distance,
    find_default_image,
)

# ---- Tunable settings ------------------------------------------------------
# Keep every STRIDE-th pixel in each direction. 2 -> about 1/4 of the points.
# Bigger = lighter, coarser mesh. 1 = every pixel (heavy).
STRIDE = 2

# A triangle is cut if, along any of its edges, the depth changes by more than
# this fraction:   |z_a - z_b| / min(z_a, z_b)  >  MAX_DEPTH_JUMP
# Example: 0.15 means "one neighbor is more than 15% farther than the other".
# Smaller -> cuts more (more holes, fewer rubber-sheet streaks).
# Larger  -> cuts less (fewer holes, more stretched triangles at object edges).
MAX_DEPTH_JUMP = 0.15

MAX_USDZ_MB = 20  # warn if the exported file is bigger than this
# ---------------------------------------------------------------------------


def build_grid_mesh(z: np.ndarray, stride: int = STRIDE, max_jump: float = MAX_DEPTH_JUMP) -> dict:
    """Build a triangle mesh from a per-pixel distance map z (H x W).

    Returns a dict with: points (N,3), faces (M,3), uvs (N,2), rows/cols (N,)
    (the original pixel of each vertex), plus counts for the report.
    """
    height, width = z.shape

    # 1) One 3D point per pixel (Step 2 math), then keep every `stride`-th one.
    #    We back-project the FULL image first so the camera model stays correct.
    grid = back_project(z).reshape(height, width, 3)
    rows = np.arange(0, height, stride)
    cols = np.arange(0, width, stride)
    points = grid[np.ix_(rows, cols)]          # (h, w, 3)
    h, w = points.shape[:2]
    zs = points[..., 2]

    # 2) Two triangles per 2x2 square. `idx` numbers every kept vertex.
    idx = np.arange(h * w).reshape(h, w)
    tl, tr = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()   # top-left / top-right
    bl, br = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()     # bottom-left / bottom-right
    # Counter-clockwise when seen from the camera = front side faces the viewer.
    faces = np.concatenate([np.stack([tl, bl, tr], axis=1), np.stack([tr, bl, br], axis=1)])
    total_triangles = len(faces)

    # 3) Cut triangles that straddle a big depth jump.
    zf = zs.ravel()
    za, zb, zc = zf[faces[:, 0]], zf[faces[:, 1]], zf[faces[:, 2]]

    def jump(p, q):  # relative depth change between two vertices
        return np.abs(p - q) / np.minimum(p, q)

    worst = np.maximum(np.maximum(jump(za, zb), jump(zb, zc)), jump(zc, za))
    faces = faces[worst <= max_jump]
    cut = total_triangles - len(faces)

    # 4) Remove vertices no triangle uses anymore, and renumber the faces.
    used, new_faces = np.unique(faces, return_inverse=True)
    faces = new_faces.reshape(-1, 3)
    points = points.reshape(-1, 3)[used]
    pix_rows = np.repeat(rows, w)[used]            # original pixel row of each vertex
    pix_cols = np.tile(cols, h)[used]              # original pixel column

    # 5) UV = where in the photo this vertex lives (0..1). v is flipped because
    #    image rows count from the top but texture v counts from the bottom.
    uvs = np.stack([pix_cols / width, 1.0 - pix_rows / height], axis=1).astype(np.float32)

    return {
        "points": points, "faces": faces, "uvs": uvs,
        "rows": pix_rows, "cols": pix_cols,
        "total_triangles": total_triangles, "cut": cut,
    }


def vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Smooth normals: add up the normals of the triangles touching each vertex."""
    p0, p1, p2 = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    face_n = np.cross(p1 - p0, p2 - p0)  # length ~ triangle area, so big triangles count more
    normals = np.zeros_like(points)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_n)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return (normals / np.maximum(length, 1e-12)).astype(np.float32)


def write_usdz(mesh: dict, image_path: Path, usdz_path: Path) -> None:
    """Write mesh + material (photo as texture) into a .usdz file.

    A .usdz is a zip (no compression) holding a scene file and its textures.
    The scene is saved as binary .usdc (about 4x smaller than text .usda).
    """
    # Our camera space has Z pointing AWAY from the camera (left-handed). USD is
    # right-handed with the camera looking down -Z. Flipping the sign of Z fixes
    # that without mirroring the picture.
    points = mesh["points"] * np.array([1, 1, -1], dtype=np.float32)
    # The picture seen from the camera side is unchanged by flipping Z, so the
    # counter-clockwise winding from build_grid_mesh stays correct: keep it as is.
    # (An earlier version swapped two corners here, which turned every triangle
    # inside-out and made the front black.)
    faces = mesh["faces"]
    # Normals are computed from the FINAL points + faces, so they always agree
    # with the winding (right-hand rule: counter-clockwise -> normal toward viewer).
    normals = vertex_normals(points, faces)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        texture_name = "texture.png"
        Image.open(image_path).convert("RGB").save(tmp / texture_name)

        stage = Usd.Stage.CreateNew(str(tmp / "scene.usdc"))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/Root")
        stage.SetDefaultPrim(root.GetPrim())

        # --- the mesh ---
        usd_mesh = UsdGeom.Mesh.Define(stage, "/Root/Mesh")
        usd_mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
        usd_mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
        usd_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype(np.int32)))
        usd_mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
        usd_mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        usd_mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)  # don't smooth/round it
        usd_mesh.CreateDoubleSidedAttr(True)
        lo, hi = points.min(axis=0).tolist(), points.max(axis=0).tolist()  # .tolist() -> plain floats
        usd_mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*lo), Gf.Vec3f(*hi)]))
        st = UsdGeom.PrimvarsAPI(usd_mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray.FromNumpy(mesh["uvs"]))

        # --- the material: UsdPreviewSurface whose color comes from the photo ---
        material = UsdShade.Material.Define(stage, "/Root/Material")
        surface = UsdShade.Shader.Define(stage, "/Root/Material/Surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)

        reader = UsdShade.Shader.Define(stage, "/Root/Material/UvReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        reader_out = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        tex = UsdShade.Shader.Define(stage, "/Root/Material/PhotoTexture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_name))
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader_out)
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
        tex_rgb = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)

        # The photo already contains its own lighting, so show it "as is":
        # emissive = the texture (self-lit, ignores scene lights), diffuse = black
        # (so lights don't add a second layer of shading on top).
        surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex_rgb)
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
        material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(usd_mesh.GetPrim()).Bind(material)

        stage.GetRootLayer().Save()

        usdz_path.parent.mkdir(exist_ok=True)
        if usdz_path.exists():
            usdz_path.unlink()
        # Zips scene.usda + texture.png into one .usdz file.
        if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(tmp / "scene.usdc")), str(usdz_path)):
            raise SystemExit("USD failed to create the .usdz package.")


def save_preview(mesh: dict, image: np.ndarray, path: Path) -> None:
    """Draw the mesh as colored triangles: straight-on and turned 30 degrees."""
    pts, faces = mesh["points"], mesh["faces"]
    # Color of each triangle = photo color at the middle of the triangle.
    r = mesh["rows"][faces].mean(axis=1).astype(int)
    c = mesh["cols"][faces].mean(axis=1).astype(int)
    colors = image[r, c] / 255.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 6), facecolor="#222222")
    for ax, angle in zip(axes, (0.0, 30.0)):
        a = np.radians(angle)
        # Turn the scene around the vertical axis, around the middle of the scene.
        center = np.array([0.0, 0.0, float(np.median(pts[:, 2]))])
        q = pts - center
        x = q[:, 0] * np.cos(a) + q[:, 2] * np.sin(a)
        depth = -q[:, 0] * np.sin(a) + q[:, 2] * np.cos(a)
        screen = np.stack([x, q[:, 1]], axis=1)
        order = np.argsort(-depth[faces].mean(axis=1))  # painter's algorithm: far first
        ax.add_collection(PolyCollection(screen[faces[order]], facecolors=colors[order],
                                         edgecolors="face", linewidths=0.3))
        ax.set_xlim(screen[:, 0].min(), screen[:, 0].max())
        ax.set_ylim(screen[:, 1].min(), screen[:, 1].max())
        ax.set_aspect("equal")
        ax.set_facecolor("#222222")  # holes show as dark background
        ax.set_title("front view" if angle == 0 else f"turned {angle:.0f} degrees", color="white")
        ax.axis("off")
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn a photo + depth map into a textured .usdz mesh.")
    parser.add_argument("image", nargs="?", type=Path, help="photo path (default: first image in samples/)")
    parser.add_argument("depth", nargs="?", type=Path, help="depth .npy path (default: outputs/<name>_depth.npy)")
    args = parser.parse_args()

    image_path = args.image or find_default_image()
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")
    depth_path = args.depth or OUTPUTS_DIR / f"{image_path.stem}_depth.npy"
    if not depth_path.exists():
        raise SystemExit(f"Depth file not found: {depth_path}\nRun src/depth.py on the photo first.")

    start = time.perf_counter()
    image = np.asarray(Image.open(image_path).convert("RGB"))
    depth = np.load(depth_path)
    if image.shape[:2] != depth.shape:
        raise SystemExit(f"Photo is {image.shape[:2]} but depth map is {depth.shape}; they must match.")

    mesh = build_grid_mesh(depth_to_distance(depth))
    print(f"Vertices:  {len(mesh['points']):,}")
    print(f"Triangles: {len(mesh['faces']):,}")
    print(f"Cut:       {mesh['cut']:,} of {mesh['total_triangles']:,} triangles "
          f"({100 * mesh['cut'] / mesh['total_triangles']:.1f}%) crossed a depth jump > {MAX_DEPTH_JUMP:.0%}")

    OUTPUTS_DIR.mkdir(exist_ok=True)
    usdz_path = OUTPUTS_DIR / f"{image_path.stem}.usdz"
    write_usdz(mesh, image_path, usdz_path)
    size_mb = usdz_path.stat().st_size / 1e6
    print(f"Saved {usdz_path.relative_to(PROJECT_ROOT)} ({size_mb:.2f} MB)")
    if size_mb > MAX_USDZ_MB:
        print(f"WARNING: bigger than {MAX_USDZ_MB} MB. Raise STRIDE to make it lighter.")

    preview = OUTPUTS_DIR / f"{image_path.stem}_mesh_preview.png"
    save_preview(mesh, image, preview)
    print(f"Saved {preview.relative_to(PROJECT_ROOT)}")
    print(f"Time: {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
