// The soft layer behind the scene. When you turn the scene, places the camera never saw
// open up behind objects; this fills them with a blurred guess made from what is around
// them. It is only for looking at: the real mesh, its numbers and the .glb stay the same.
//
// Pure maths, like depth-mesh.js, so `npm test` can check it in Node.
import { buildMesh, setDepthStrength, STRIDE } from "./depth-mesh.js";

const REACH = 0.2; // how far the background spreads in behind objects, as a share of the photo
const JUMP = 0.1; // nearness (0..1) that must separate an object from its background
const EDGE = 2; // points next to a cut are a mix of object and background, so skip their colour
const SOFTNESS = 0.012; // blur radius, as a share of the photo
const BORDER_SLOPE = 1.6; // how fast the layer may fall back from the photo's border (see step 3)

/**
 * Returns { mesh, colours, cols, rows }: a mesh with no cuts that lies behind the real
 * one, and one blurred RGBA colour per grid point.
 * `rgba` is the photo's pixels, already shrunk to the grid size (cols x rows).
 */
export function buildBackdrop(depth, width, height, rgba) {
  // Same grid as the real mesh, but nothing is cut, so it has no holes.
  const mesh = buildMesh(depth, width, height, { maxJump: Infinity });
  const cols = Math.ceil(width / STRIDE);
  const rows = Math.ceil(height / STRIDE);
  const { nearness } = mesh;
  const size = Math.max(cols, rows);

  // 1) Depth: let the background spread in behind the objects in front of it.
  const { spread, covered } = spreadBackground(nearness, cols, rows, Math.round(REACH * size));

  // 2) Colour: wipe out the objects, let the colours around them grow inwards, then blur.
  const unknown = blur(covered, cols, rows, EDGE).map((x) => (x > 1e-4 ? 1 : 0));
  const colours = new Uint8ClampedArray(cols * rows * 4).fill(255);
  const from = growInwards(unknown, cols, rows);
  for (let c = 0; c < 3; c++) {
    const channel = Float32Array.from(unknown, (_, i) => rgba[i * 4 + c]);
    for (const [i, neighbours] of from) {
      channel[i] = neighbours.reduce((sum, j) => sum + channel[j], 0) / neighbours.length;
    }
    blur(channel, cols, rows, Math.max(1, Math.round(SOFTNESS * size))).forEach((x, i) => (colours[i * 4 + c] = x));
  }

  // 3) Smooth the depth, with two limits. It must stay behind the real mesh. And it may only
  //    fall back gradually from the photo's border: a far point right beside a near border
  //    would slide out past the edge of the scene when you turn it.
  const smooth = blur(spread, cols, rows, Math.max(1, Math.round(0.02 * size)));
  const real = nearness.slice();
  const slope = BORDER_SLOPE / size;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const i = r * cols + c;
      const nearest = Math.max(
        real[r * cols] - c * slope,
        real[r * cols + cols - 1] - (cols - 1 - c) * slope,
        real[c] - r * slope,
        real[(rows - 1) * cols + c] - (rows - 1 - r) * slope,
      );
      nearness[i] = Math.min(real[i], Math.max(smooth[i], nearest));
    }
  }
  setDepthStrength(mesh, 1);
  return { mesh, colours, cols, rows };
}

/**
 * Start wherever something is clearly in front of what is next to it, and walk `steps`
 * points into that object, giving each point the depth of the background it was reached
 * from. It stops at the far side of the object: what shows beyond it is background the
 * camera did see. covered[i] is 1 where a point was given a new depth.
 */
function spreadBackground(nearness, cols, rows, steps) {
  const spread = nearness.slice();
  const covered = new Float32Array(nearness.length);
  const object = nearness.slice(); // how near the object is that a covered point belongs to
  for (let step = 0; step < steps; step++) {
    const changes = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        if (covered[i]) continue;
        let sum = 0;
        let count = 0;
        let nearest = nearness[i];
        const look = (j) => {
          if (nearness[i] - spread[j] < JUMP) return; // nothing hidden here
          if (covered[j] && object[j] - nearness[i] > JUMP) return; // past the object's edge
          nearest = Math.max(nearest, object[j]);
          sum += spread[j];
          count++;
        };
        if (c > 0) look(i - 1);
        if (c < cols - 1) look(i + 1);
        if (r > 0) look(i - cols);
        if (r < rows - 1) look(i + cols);
        if (count) changes.push([i, sum / count, nearest]);
      }
    }
    if (!changes.length) break;
    for (const [i, background, nearest] of changes) {
      covered[i] = 1;
      spread[i] = background;
      object[i] = nearest;
    }
  }
  return { spread, covered };
}

/** The order to fill unknown points in, ring by ring, and which neighbours to average. */
function growInwards(unknown, cols, rows) {
  const missing = unknown.slice();
  const order = [];
  let left = [];
  missing.forEach((x, i) => x && left.push(i));
  while (left.length) {
    const ring = [];
    const later = [];
    for (const i of left) {
      const c = i % cols;
      const neighbours = [];
      if (c > 0 && !missing[i - 1]) neighbours.push(i - 1);
      if (c < cols - 1 && !missing[i + 1]) neighbours.push(i + 1);
      if (i >= cols && !missing[i - cols]) neighbours.push(i - cols);
      if (i < cols * (rows - 1) && !missing[i + cols]) neighbours.push(i + cols);
      if (neighbours.length) ring.push([i, neighbours]);
      else later.push(i);
    }
    if (!ring.length) break; // nothing known anywhere
    for (const [i] of ring) missing[i] = 0;
    order.push(...ring);
    left = later;
  }
  return order;
}

/** Three running averages in a row, along rows and then columns: one smooth blur. */
function blur(src, cols, rows, radius) {
  let from = Float32Array.from(src);
  let to = new Float32Array(src.length);
  const line = (start, step, length) => {
    const at = (i) => from[start + Math.min(Math.max(i, 0), length - 1) * step];
    let sum = 0;
    for (let j = -radius; j <= radius; j++) sum += at(j);
    for (let i = 0; i < length; i++) {
      to[start + i * step] = sum / (2 * radius + 1);
      sum += at(i + radius + 1) - at(i - radius);
    }
  };
  for (let pass = 0; pass < 3; pass++) {
    for (let r = 0; r < rows; r++) line(r * cols, 1, cols);
    [from, to] = [to, from];
    for (let c = 0; c < cols; c++) line(c, cols, rows);
    [from, to] = [to, from];
  }
  return from;
}
