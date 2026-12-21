// Paints a depth map with the "inferno" colours (bright = near, dark = far), like the
// Python preview. The stops are matplotlib's inferno at 0, 1/8, 2/8 ... 1.
const STOPS = [
  [0, 0, 4], [33, 12, 74], [87, 16, 110], [138, 34, 106], [188, 55, 84],
  [228, 90, 49], [249, 142, 9], [249, 203, 53], [252, 255, 164],
];

/** `nearness` is 0..1 (see normalizeDepth). Returns a canvas. */
export function paintDepth(nearness, width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(width, height);
  for (let i = 0; i < nearness.length; i++) {
    const x = nearness[i] * (STOPS.length - 1);
    const k = Math.min(Math.floor(x), STOPS.length - 2);
    for (let c = 0; c < 3; c++) image.data[i * 4 + c] = STOPS[k][c] + (STOPS[k + 1][c] - STOPS[k][c]) * (x - k);
    image.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
  return canvas;
}
