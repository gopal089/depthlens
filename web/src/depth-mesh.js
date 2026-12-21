// Depth map -> distances -> 3D points -> triangle mesh.
//
// A port of the Python reference (src/pointcloud.py: depth_to_distance, back_project;
// src/mesh.py: build_grid_mesh) with the SAME constants. Pure maths: no three.js and no
// browser APIs, so `npm test` can compare it with Python in Node.
//
// Math.fround rounds a JavaScript number (64-bit) to 32 bits. Python does these steps
// in float32, and a triangle right at the 15% limit can flip if the rounding differs.

const f32 = Math.fround;

export const NEAR = 1; // distance given to the nearest pixel
export const FAR = 5; // distance given to the farthest pixel
export const HFOV_DEG = 60; // assumed horizontal field of view of the camera
export const STRIDE = 2; // keep every 2nd pixel in each direction
export const MAX_DEPTH_JUMP = 0.15; // cut triangles whose corners differ by more than 15%

/** Relative depth (bigger = nearer) -> nearness 0..1 (1 = nearest pixel, 0 = farthest). */
export function normalizeDepth(depth) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const d of depth) {
    if (d < lo) lo = d;
    if (d > hi) hi = d;
  }
  const range = f32(f32(hi - lo) + f32(1e-8));
  return Float32Array.from(depth, (d) => f32(d - lo) / range);
}

/** Nearness 0..1 -> distance NEAR..far, blended in INVERSE distance (1/z). */
export function nearnessToDistance(n, far = FAR) {
  const inverseZ = f32(f32(n / NEAR) + f32(f32(1 - n) / far));
  return f32(1 / inverseZ);
}

/**
 * Depth map (row by row, row 0 = top) -> mesh.
 *
 * positions are in three.js axes: X right, Y up, and -Z away from the viewer. That is
 * Python's mesh with the sign of Z flipped, exactly like its .usdz export.
 */
export function buildMesh(depth, width, height, { stride = STRIDE, maxJump = MAX_DEPTH_JUMP } = {}) {
  if (depth.length !== width * height) throw new Error("Depth map size does not match width x height");
  const nearnessMap = normalizeDepth(depth);

  // 1) One grid point for every `stride`-th pixel.
  const cols = Math.ceil(width / stride);
  const rows = Math.ceil(height / stride);
  const gridNearness = new Float32Array(rows * cols);
  const gridZ = new Float32Array(rows * cols);
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const n = nearnessMap[r * stride * width + c * stride];
      gridNearness[r * cols + c] = n;
      gridZ[r * cols + c] = nearnessToDistance(n);
    }
  }

  // 2) Two triangles per square, and 3) cut those that cross a big depth jump:
  //    |z_a - z_b| / min(z_a, z_b) > maxJump on any edge.
  const limit = f32(maxJump);
  const jump = (p, q) => f32(f32(Math.abs(p - q)) / Math.min(p, q));
  const totalTriangles = 2 * (rows - 1) * (cols - 1);
  const kept = new Uint32Array(totalTriangles * 3);
  let k = 0;
  const addIfSmooth = (a, b, c) => {
    const za = gridZ[a];
    const zb = gridZ[b];
    const zc = gridZ[c];
    if (jump(za, zb) > limit || jump(zb, zc) > limit || jump(zc, za) > limit) return;
    kept[k++] = a;
    kept[k++] = b;
    kept[k++] = c;
  };
  // Same order as Python: every top-left triangle first, then every bottom-right one.
  // Counter-clockwise seen from the camera = the front faces the viewer.
  for (let half = 0; half < 2; half++) {
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const tl = r * cols + c;
        const tr = tl + 1;
        const bl = tl + cols;
        const br = bl + 1;
        if (half === 0) addIfSmooth(tl, bl, tr);
        else addIfSmooth(tr, bl, br);
      }
    }
  }

  // 4) Drop points that no triangle uses, and renumber the rest in order.
  const newIndex = new Int32Array(rows * cols).fill(-1);
  for (let i = 0; i < k; i++) newIndex[kept[i]] = 0;
  let vertexCount = 0;
  for (let i = 0; i < newIndex.length; i++) if (newIndex[i] === 0) newIndex[i] = vertexCount++;
  const indices = new Uint32Array(k);
  for (let i = 0; i < k; i++) indices[i] = newIndex[kept[i]];

  // 5) Pinhole camera: each pixel looks along a ray (x, y, 1). UVs say where in the
  //    photo a point lives; v is flipped because textures count from the bottom.
  const focal = width / 2 / Math.tan((HFOV_DEG * (Math.PI / 180)) / 2);
  const pixels = new Float32Array(vertexCount * 2); // (column - centre, row - centre)
  const nearness = new Float32Array(vertexCount);
  const uvs = new Float32Array(vertexCount * 2);
  for (let i = 0; i < newIndex.length; i++) {
    const v = newIndex[i];
    if (v < 0) continue;
    const row = Math.floor(i / cols) * stride;
    const col = (i % cols) * stride;
    pixels[v * 2] = col - width / 2;
    pixels[v * 2 + 1] = row - height / 2;
    nearness[v] = gridNearness[i];
    uvs[v * 2] = col / width;
    uvs[v * 2 + 1] = 1 - row / height;
  }

  const mesh = {
    pixels,
    nearness,
    focal,
    uvs,
    indices,
    positions: new Float32Array(vertexCount * 3),
    vertexCount,
    triangleCount: k / 3,
    totalTriangles,
    cutTriangles: totalTriangles - k / 3,
  };
  setDepthStrength(mesh, 1);
  return mesh;
}

/**
 * Depth strength: 1 = exactly Python's distances (1 to 5), 0 = flat, 2 = 1 to 9.
 * Points slide along their own camera ray, so the photo looks the same from the front.
 * Only positions change; the cuts stay the ones made at strength 1.
 */
export function setDepthStrength(mesh, strength) {
  const far = NEAR + (FAR - NEAR) * strength;
  const { positions, pixels, nearness, focal } = mesh;
  for (let v = 0; v < nearness.length; v++) {
    const z = nearnessToDistance(nearness[v], far);
    positions[v * 3] = (pixels[v * 2] * z) / focal;
    positions[v * 3 + 1] = (-pixels[v * 2 + 1] * z) / focal;
    positions[v * 3 + 2] = -z;
  }
}

/** Resize a depth map with bilinear blending (pixel centres aligned, like the Python resize). */
export function resizeDepth(src, srcW, srcH, dstW, dstH) {
  if (srcW === dstW && srcH === dstH) return src;
  const out = new Float32Array(dstW * dstH);
  const clamp = (x, max) => Math.min(Math.max(x, 0), max);
  for (let y = 0; y < dstH; y++) {
    const sy = clamp(((y + 0.5) * srcH) / dstH - 0.5, srcH - 1);
    const y0 = Math.floor(sy);
    const y1 = Math.min(y0 + 1, srcH - 1);
    const fy = sy - y0;
    for (let x = 0; x < dstW; x++) {
      const sx = clamp(((x + 0.5) * srcW) / dstW - 0.5, srcW - 1);
      const x0 = Math.floor(sx);
      const x1 = Math.min(x0 + 1, srcW - 1);
      const fx = sx - x0;
      const top = src[y0 * srcW + x0] * (1 - fx) + src[y0 * srcW + x1] * fx;
      const bottom = src[y1 * srcW + x0] * (1 - fx) + src[y1 * srcW + x1] * fx;
      out[y * dstW + x] = top * (1 - fy) + bottom * fy;
    }
  }
  return out;
}
