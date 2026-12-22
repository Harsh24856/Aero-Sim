import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";

/** The engine GLBs hold up to 440 meshes that share about ten materials. For a model nobody
 *  moves the parts of, one mesh per material looks the same and costs ten draw calls. */
export function mergeByMaterial(scene: THREE.Object3D, remap: (m: THREE.Material) => THREE.Material = (m) => m): THREE.Group {
  scene.updateMatrixWorld(true);
  const byMaterial = new Map<THREE.Material, THREE.BufferGeometry[]>();
  scene.traverse((o) => {
    if (!(o instanceof THREE.Mesh) || Array.isArray(o.material)) return;
    const src = o.geometry as THREE.BufferGeometry;
    const geo = new THREE.BufferGeometry();
    for (const name of ["position", "normal"] as const) {
      const a = src.getAttribute(name);
      // The files are quantized to integers, which cannot hold world-space values.
      const f = new Float32Array(a.count * 3);
      for (let i = 0; i < a.count; i++) { f[i * 3] = a.getX(i); f[i * 3 + 1] = a.getY(i); f[i * 3 + 2] = a.getZ(i); }
      geo.setAttribute(name, new THREE.BufferAttribute(f, 3));
    }
    const index = src.index ? Array.from(src.index.array) : Array.from({ length: src.getAttribute("position").count }, (_, i) => i);
    // A mirrored part (negative scale) needs its winding turned back over.
    if (o.matrixWorld.determinant() < 0) for (let i = 0; i < index.length; i += 3) [index[i], index[i + 1]] = [index[i + 1], index[i]];
    geo.setIndex(index);
    geo.applyMatrix4(o.matrixWorld);
    const list = byMaterial.get(o.material);
    if (list) list.push(geo); else byMaterial.set(o.material, [geo]);
  });
  const out = new THREE.Group();
  for (const [material, geos] of byMaterial) {
    const mesh = new THREE.Mesh(mergeGeometries(geos), remap(material));
    mesh.castShadow = mesh.receiveShadow = true;
    out.add(mesh);
    geos.forEach((g) => g.dispose());
  }
  return out;
}
