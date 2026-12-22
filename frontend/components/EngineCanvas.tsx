"use client";

import { Suspense, useEffect, useMemo, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { useGLTF, OrbitControls, ContactShadows, Bounds, Center } from "@react-three/drei";
import * as THREE from "three";
import SafeEnvironment from "@/components/SafeEnvironment";
import { ENGINES, type EngineId } from "@/lib/engines";
import { mergeByMaterial } from "@/lib/mergeByMaterial";
import { hasWebGL } from "@/lib/webgl";

/**
 * Clear coat for the coated surfaces, by material name.
 *
 * The PBR values baked into the GLBs are right (they match each export's .mtl), so no colour
 * is corrected here. What glTF's metallic-roughness model cannot express is a pigmented base
 * under a transparent layer: paint, glaze, moulded polymer and extruded hose. Bare alloys,
 * rubber and the paper filter_media are left out on purpose - a coat there reads as wet.
 */
type Coat = [clearcoat: number, roughness: number];
const LOOK: Record<EngineId, { yaw?: number; margin?: number; coats: Record<string, Coat> }> = {
  Rotax_914_ULF: { coats: {} },
  Rotax_912_ULS: { yaw: Math.PI / 4, coats: { rotax_teal: [0.85, 0.18], black_crinkle: [0.25, 0.55] } },
  Rotax_915_iS: { coats: { black_crinkle: [0.25, 0.55] } },
  // The most compact of the four models: a tighter frame keeps it the same size on screen.
  Rotax_916_iS: { margin: 0.9, coats: { plug_ceramic: [0.9, 0.1], black_polymer: [0.45, 0.35], fuel_line: [0.3, 0.4] } },
};

const pathOf = (id: EngineId) => ENGINES.find((e) => e.id === id)!.glb;
export const preloadEngine = (id: EngineId) => useGLTF.preload(pathOf(id));

function Model({ id }: { id: EngineId }) {
  const { scene } = useGLTF(pathOf(id));
  const { yaw = 0, coats } = LOOK[id];
  const model = useMemo(() => mergeByMaterial(scene, (m) => {
    const coat = coats[m.name];
    if (!coat || !(m instanceof THREE.MeshStandardMaterial)) return m;
    // A new material: the loaded one is shared with useGLTF's cache.
    const physical = new THREE.MeshPhysicalMaterial();
    THREE.MeshStandardMaterial.prototype.copy.call(physical, m);
    [physical.clearcoat, physical.clearcoatRoughness] = coat;
    return physical;
  }), [scene, coats]);
  useEffect(() => () => model.children.forEach((c) => (c as THREE.Mesh).geometry.dispose()), [model]);
  return <primitive object={model} rotation={[0, yaw, 0]} />;
}

/** One engine on a lit floor, drag to turn. It draws only when something changes. */
export default function EngineCanvas({ id }: { id: EngineId }) {
  const [ok] = useState(hasWebGL);
  if (!ok) return <p className="grid h-full place-items-center p-6 text-center text-sm text-on-surface-variant">3D view unavailable: this browser has no WebGL.</p>;
  return (
    <Canvas
      frameloop="demand"
      camera={{ fov: 40, position: [3.2, 2.2, 4.2] }}
      dpr={[1, 1.75]}
      shadows
      // Most materials here are bare metal: nearly all of their look is reflected environment.
      // Linear tone mapping crushes that into mud; ACES keeps the highlight roll-off.
      gl={{ toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 1.15, antialias: true }}
      className="block h-full w-full"
    >
      {/* Low ambient on purpose: it does nothing for metal and flattens everything else. */}
      <ambientLight intensity={0.15} />
      <directionalLight position={[5, 8, 5]} intensity={2.1} castShadow shadow-mapSize={[1024, 1024]} shadow-bias={-0.0004} />
      {/* A cool rim keeps the warm parts (bronze, hose, filter) apart from each other. */}
      <directionalLight position={[-6, 2.5, -4]} intensity={0.55} color="#8fbcd4" />
      <Suspense fallback={null}>
        <Bounds key={id} fit clip observe margin={LOOK[id].margin ?? 1.1}>
          <Center><Model id={id} /></Center>
        </Bounds>
        <SafeEnvironment preset="city" environmentIntensity={1.25} />
        <ContactShadows key={`floor-${id}`} position={[0, -1, 0]} opacity={0.45} scale={8} blur={2.2} far={2} />
      </Suspense>
      <OrbitControls enableZoom={false} enablePan={false} minPolarAngle={Math.PI / 3} maxPolarAngle={Math.PI / 1.8} />
    </Canvas>
  );
}
