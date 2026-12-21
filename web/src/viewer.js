// The 3D view: draws the mesh with three.js, and handles rotate, zoom and motion.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { HFOV_DEG, setDepthStrength } from "./depth-mesh.js";

const MARGIN = 1.15; // leave a little space above and below the photo
const SIDE_MARGIN = 1.35; // and more at the sides, where near things swing out
const SWAY_ANGLE = 0.035; // radians left and right (2 degrees), too little to open gaps
const SWAY_SECONDS = 9;
const MAX_TURN = THREE.MathUtils.degToRad(12); // left or right; further round, too much of the view is a guess
const MAX_TILT = THREE.MathUtils.degToRad(7); // up or down, where the guess looks rougher
const TURN_NOTICED = 0.05; // radians (about 3 degrees) before a drag counts as a turn

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(60, 1, 0.02, 200);
    this.aspect = 1; // photo height / width
    this.strength = 1;
    this.restAngles = [0, Math.PI / 2]; // where the view was before the user turned it
    this.turned = false;
    this.calm = matchMedia("(prefers-reduced-motion: reduce)").matches;

    this.controls = new OrbitControls(this.camera, canvas);
    Object.assign(this.controls, {
      enableDamping: true,
      enablePan: false,
      minAzimuthAngle: -MAX_TURN,
      maxAzimuthAngle: MAX_TURN,
      minPolarAngle: Math.PI / 2 - MAX_TILT,
      maxPolarAngle: Math.PI / 2 + MAX_TILT,
    });
    this.controls.addEventListener("start", () => this.stopMotion());
    this.controls.addEventListener("change", () => {
      this.checkTurned();
      this.requestDraw();
    });
    canvas.addEventListener("wheel", () => this.stopMotion(), { passive: true });
    canvas.addEventListener("keydown", (e) => this.onKey(e));
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
  }

  /**
   * Show a mesh from buildMesh(), with the soft layer from buildBackdrop() behind it.
   * `front` and `back` are { data, photo, depthMap }: a mesh and two canvases.
   */
  setMesh(front, back, { strength = 1 } = {}) {
    for (const layer of [this.mesh, this.backdrop]) {
      if (!layer) continue;
      this.scene.remove(layer);
      layer.geometry.dispose();
      layer.material.dispose();
      layer.userData.photo.dispose();
      layer.userData.depthMap.dispose();
    }
    const { data, photo } = front;
    this.data = data;
    this.backdropData = back.data;
    this.mesh = this.makeLayer(front);
    this.backdrop = this.makeLayer(back);
    this.photoTexture = this.mesh.userData.photo;
    // Draw the soft layer first, then forget its depth, so the real scene is always on top.
    this.backdrop.renderOrder = -1;
    this.mesh.onBeforeRender = (renderer) => renderer.clearDepth();
    this.scene.add(this.backdrop, this.mesh);

    this.aspect = photo.height / photo.width;
    const { nearness } = data;
    this.middleVertex = nearness.indexOf(nearness.slice().sort()[nearness.length >> 1]);
    this.applyStrength(strength);
    this.resetView();
  }

  makeLayer({ data, photo, depthMap }) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(data.positions, 3).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute("uv", new THREE.BufferAttribute(data.uvs, 2));
    geometry.setIndex(new THREE.BufferAttribute(data.indices, 1));
    const textures = { photo: this.makeTexture(photo), depthMap: this.makeTexture(depthMap) };
    // MeshBasicMaterial is "unlit": the photo already contains its own lighting.
    const layer = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ map: textures.photo, side: THREE.DoubleSide }));
    layer.userData = textures;
    layer.frustumCulled = false;
    return layer;
  }

  makeTexture(canvas) {
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
    return texture;
  }

  showDepth(on) {
    for (const { material, userData } of [this.mesh, this.backdrop]) material.map = on ? userData.depthMap : userData.photo;
    this.requestDraw();
  }

  /** Start at the photo's own viewpoint, looking at the middle distance of the scene. */
  resetView() {
    this.stopDrift();
    this.controls.target.set(0, 0, -this.middleDistance);
    this.camera.position.set(0, 0, 0);
    this.camera.lookAt(this.controls.target);
    this.restAngles = [0, Math.PI / 2];
    this.turned = false;
    this.updateZoomLimits();
    this.controls.update();
    this.checkTurned();
    this.resize();
  }

  /** Drop any momentum left from a drag, so it cannot push the next view. */
  stopDrift() {
    this.controls.enableDamping = false;
    this.controls.update(); // without damping, this uses up what is left
    this.controls.enableDamping = true;
  }

  updateZoomLimits() {
    this.controls.minDistance = this.middleDistance * 0.35;
    this.controls.maxDistance = this.middleDistance * 2.5;
  }

  applyStrength(strength) {
    this.strength = strength;
    setDepthStrength(this.data, strength);
    setDepthStrength(this.backdropData, strength);
    for (const layer of [this.mesh, this.backdrop]) layer.geometry.attributes.position.needsUpdate = true;

    // Turn around the middle of the scene. As the scene gets deeper that point moves
    // away, so the camera orbit grows with it and the picture keeps its size.
    const middle = -this.data.positions[this.middleVertex * 3 + 2];
    if (this.middleDistance) {
      const offset = this.camera.position.clone().sub(this.controls.target).multiplyScalar(middle / this.middleDistance);
      this.controls.target.set(0, 0, -middle);
      this.camera.position.copy(this.controls.target).add(offset);
    }
    this.middleDistance = middle;
    this.updateZoomLimits();
    this.requestDraw();
  }

  /** Swell from flat to 3D, then sway gently until someone touches the scene. */
  reveal(strength = 1) {
    if (this.calm) {
      this.applyStrength(strength);
      return;
    }
    this.motion = { start: performance.now(), from: 0, to: strength };
    this.requestDraw();
  }

  stopMotion() {
    if (!this.motion) return;
    if (this.strength !== this.motion.to) this.applyStrength(this.motion.to);
    this.controls.update(); // the sway moved the camera directly, so let the controls catch up
    this.motion = null;
    this.restAngles = [this.controls.getAzimuthalAngle(), this.controls.getPolarAngle()];
  }

  /** Tell the page whether the user (not the sway) has turned the scene away from the front. */
  checkTurned() {
    const { controls, restAngles } = this;
    const away = (azimuth, polar) =>
      Math.hypot(controls.getAzimuthalAngle() - azimuth, controls.getPolarAngle() - polar) > TURN_NOTICED;
    if (!this.motion && away(...restAngles)) this.turned = true;
    this.onTurned?.(this.turned && away(0, Math.PI / 2));
  }

  runMotion(now) {
    const seconds = (now - this.motion.start) / 1000;
    const { from, to } = this.motion;
    const t = Math.min(Math.max((seconds - 0.35) / 1.3, 0), 1);
    const strength = from + (to - from) * (1 - (1 - t) ** 3);
    if (strength !== this.strength) this.applyStrength(strength);
    this.placeCamera(SWAY_ANGLE * Math.sin((Math.max(seconds - 0.35, 0) / SWAY_SECONDS) * 2 * Math.PI));
  }

  placeCamera(azimuth, polar = Math.PI / 2, radius = this.middleDistance) {
    this.camera.position.setFromSphericalCoords(radius, polar, azimuth).add(this.controls.target);
    this.camera.lookAt(this.controls.target);
  }

  onKey(event) {
    const turn = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[event.key];
    const zoom = { "+": 0.9, "=": 0.9, "-": 1.1 }[event.key];
    if (!turn && !zoom) return;
    event.preventDefault();
    this.stopMotion();
    this.stopDrift();
    const c = this.controls;
    const clamp = THREE.MathUtils.clamp;
    this.placeCamera(
      clamp(c.getAzimuthalAngle() + (turn?.[0] ?? 0), c.minAzimuthAngle, c.maxAzimuthAngle),
      clamp(c.getPolarAngle() + (turn?.[1] ?? 0), c.minPolarAngle, c.maxPolarAngle),
      clamp(c.getDistance() * (zoom ?? 1), c.minDistance, c.maxDistance),
    );
    this.requestDraw();
  }

  resize() {
    const { clientWidth: w, clientHeight: h } = this.canvas.parentElement;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    // Choose the zoom so the whole photo fits, on a wide screen or a tall phone.
    const half = Math.tan(THREE.MathUtils.degToRad(HFOV_DEG / 2));
    this.camera.aspect = w / h;
    this.camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.max(half * MARGIN * this.aspect, (half * SIDE_MARGIN) / this.camera.aspect)));
    this.camera.updateProjectionMatrix();
    this.requestDraw();
  }

  /** Draw only when something changed, to save battery. */
  requestDraw() {
    if (this.pending) return;
    this.pending = requestAnimationFrame((now) => {
      this.pending = null;
      if (!this.mesh) return;
      if (this.motion) this.runMotion(now);
      else this.controls.update(); // damping; fires "change" while still moving
      this.renderer.render(this.scene, this.camera);
      if (this.motion) this.requestDraw();
    });
  }
}
