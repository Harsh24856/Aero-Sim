"use client";

import { Suspense, useMemo, useState } from "react";
import { Canvas } from "@react-three/fiber";
import * as THREE from "three";
import { useGLTF, ContactShadows, Bounds, Center } from "@react-three/drei";
import SafeEnvironment from "@/components/SafeEnvironment";
import { mergeByMaterial } from "@/lib/mergeByMaterial";
import { hasWebGL } from "@/lib/webgl";

const MODEL_PATH = "/models/blackout-fighter.glb";

// Only the paint gets tinted: paint_black is the airframe (fuselage, wings, tail),
// gloss_black the spinner, prop and canopy frame. Glass, rubber, the gunmetal
// exhausts, the cockpit and the nav lights keep their own materials, so a
// recolored plane still looks like a real aircraft.
const BODY_MATERIAL_NAMES = new Set(["paint_black", "gloss_black"]);

function PlaneMesh({ tintColor }: { tintColor?: string }) {
  const { scene } = useGLTF(MODEL_PATH);
  const model = useMemo(() => mergeByMaterial(scene, (mat) => {
    if (!tintColor || !BODY_MATERIAL_NAMES.has(mat.name)) return mat;
    const tinted = mat.clone();
    if (tinted instanceof THREE.MeshStandardMaterial) tinted.color.set(tintColor);
    return tinted;
  }), [scene, tintColor]);
  return <primitive object={model} />;
}

export type GamePlaneProps = {
  // Per-engine body color override. Undefined = the model's original materials
  // (used for the base/914 Simulator, which has no assigned tint).
  tintColor?: string;
};

// Dedicated in-game plane viewer - always non-interactive (the game itself
// controls orientation via CSS rotation to represent flight pitch, so
// draggable OrbitControls or auto-rotate would fight against that and look
// broken) and always uses the confirmed side-profile camera angle. The home
// page hero loads the same model itself (landing/world.ts).
export default function GamePlane({ tintColor }: GamePlaneProps) {
  // Without WebGL the flight display still flies, only the aircraft is not drawn.
  const [ok] = useState(hasWebGL);
  if (!ok) return null;
  return (
    <div style={{ width: "100%", height: "100%" }}>
      {/* The plane itself never moves: CSS tilts and shifts this canvas, so one drawn frame is enough. */}
      <Canvas frameloop="demand" camera={{ fov: 40, position: [-5, 0.4, 0] }} dpr={[1, 1.75]}>
        <ambientLight intensity={0.4} />
        <directionalLight position={[5, 8, 5]} intensity={1.2} castShadow />
        <directionalLight position={[-5, 2, -5]} intensity={0.3} color="#FF9100" />
        <Suspense fallback={null}>
          <Bounds fit clip margin={0.9}>
            <Center>
              <PlaneMesh tintColor={tintColor} />
            </Center>
          </Bounds>
          <SafeEnvironment preset="city" />
          <ContactShadows position={[0, -1.1, 0]} opacity={0.5} scale={10} blur={2} far={2} />
        </Suspense>
      </Canvas>
    </div>
  );
}

