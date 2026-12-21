// Saves the current mesh, with the photo as its texture, as one .glb file.
import { Mesh, MeshBasicMaterial, DoubleSide } from "three";
import { GLTFExporter } from "three/addons/exporters/GLTFExporter.js";

export async function makeGlb(viewer) {
  const texture = viewer.photoTexture;
  texture.userData.mimeType = "image/jpeg"; // photos are much smaller as JPEG than PNG
  // Always export the photo, even while the depth colours are showing.
  const mesh = new Mesh(viewer.mesh.geometry, new MeshBasicMaterial({ map: texture, side: DoubleSide }));
  mesh.name = "DepthLens";
  const buffer = await new GLTFExporter().parseAsync(mesh, { binary: true });
  return new Blob([buffer], { type: "model/gltf-binary" });
}
