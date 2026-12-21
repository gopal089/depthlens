// Checks the JavaScript mesh against the Python reference on the sample photo.
// The reference JSON is written by src/export_depth_raw.py, which runs the real
// Python code (build_grid_mesh) on the same 554x554 depth map.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { buildBackdrop } from "../src/backdrop.js";
import { buildMesh, FAR, HFOV_DEG, MAX_DEPTH_JUMP, NEAR, resizeDepth, setDepthStrength, STRIDE } from "../src/depth-mesh.js";

const fixtures = new URL("../../DepthLens/DepthLensTests/Fixtures/", import.meta.url);
const python = JSON.parse(readFileSync(new URL("home_office_mesh_reference.json", fixtures)));
const sample = readFileSync(new URL("../public/sample/home_office_depth_554x554.f32", import.meta.url));
const depth = new Float32Array(new Uint8Array(sample).buffer);

const point = (mesh, v) => [mesh.positions[v * 3], mesh.positions[v * 3 + 1], -mesh.positions[v * 3 + 2]];
const close = (a, b, eps) => a.forEach((x, i) => assert.ok(Math.abs(x - b[i]) <= eps, `${a} vs ${b}`));

test("same constants as Python", () => {
  assert.deepEqual(
    { near: NEAR, far: FAR, hfov_deg: HFOV_DEG, stride: STRIDE, max_depth_jump: MAX_DEPTH_JUMP },
    python.constants,
  );
});

test("the page ships the same depth map Python used", () => {
  assert.ok(sample.equals(readFileSync(new URL("home_office_depth_554x554.f32", fixtures))));
});

test("mesh matches Python on the sample photo", () => {
  const mesh = buildMesh(depth, python.width, python.height);
  const js = { vertices: mesh.vertexCount, triangles: mesh.triangleCount, cut: mesh.cutTriangles, total: mesh.totalTriangles };
  const py = { vertices: python.vertices, triangles: python.triangles, cut: python.cut, total: python.total_triangles };
  console.table({ Python: py, JavaScript: js });
  assert.deepEqual(js, py);
  assert.deepEqual(js, { vertices: 76402, triangles: 149177, cut: 3175, total: 152352 });

  assert.deepEqual([...mesh.indices.slice(0, 9)], python.first_faces.flat());
  assert.deepEqual([...mesh.indices.slice(-3)], python.last_face);
  python.first_points.forEach((p, v) => close(point(mesh, v), p, 1e-6));
  close(point(mesh, mesh.vertexCount - 1), python.last_point, 1e-6);
  python.first_uvs.forEach((uv, v) => close([mesh.uvs[v * 2], mesh.uvs[v * 2 + 1]], uv, 1e-6));
  const sum = [0, 0, 0];
  for (let v = 0; v < mesh.vertexCount; v++) point(mesh, v).forEach((x, i) => (sum[i] += x));
  close(sum, python.points_sum, 1e-2);
});

test("a flat wall is not cut, a big step is", () => {
  const wall = buildMesh(new Float32Array(36).fill(2), 6, 6);
  assert.deepEqual([wall.vertexCount, wall.triangleCount, wall.cutTriangles], [9, 8, 0]);
  const step = buildMesh(Float32Array.from({ length: 36 }, (_, i) => (i % 6 < 3 ? 1 : 3)), 6, 6);
  assert.deepEqual([step.triangleCount, step.cutTriangles], [4, 4]);
});

test("depth strength 0 is flat, 1 restores Python's distances", () => {
  const mesh = buildMesh(depth, python.width, python.height);
  const original = mesh.positions.slice();
  setDepthStrength(mesh, 0);
  for (let v = 0; v < mesh.vertexCount; v++) assert.ok(Math.abs(mesh.positions[v * 3 + 2] + 1) < 1e-6);
  setDepthStrength(mesh, 1);
  assert.deepEqual(mesh.positions, original);
});

test("resizing keeps a constant map constant, and the size right", () => {
  const out = resizeDepth(new Float32Array(20).fill(3), 5, 4, 9, 7);
  assert.equal(out.length, 63);
  assert.ok(out.every((x) => Math.abs(x - 3) < 1e-6));
});

test("the blurred layer has no cuts and stays behind the real scene", () => {
  const { width, height } = python;
  const cols = Math.ceil(width / STRIDE);
  const uncut = buildMesh(depth, width, height, { maxJump: Infinity });
  const { mesh, colours } = buildBackdrop(depth, width, height, new Uint8ClampedArray(uncut.vertexCount * 4).fill(90));
  assert.equal(mesh.cutTriangles, 0);
  assert.equal(mesh.vertexCount, uncut.vertexCount);
  assert.ok(mesh.nearness.every((n, v) => n <= uncut.nearness[v] && Number.isFinite(n)));
  assert.ok(colours.every((c, i) => c === (i % 4 === 3 ? 255 : 90)));
  for (let c = 0; c < cols; c++) assert.equal(mesh.nearness[c], uncut.nearness[c]); // border kept
});
