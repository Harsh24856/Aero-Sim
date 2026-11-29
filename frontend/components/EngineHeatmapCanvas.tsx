"use client";

import { Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useGLTF, OrbitControls, Bounds, Center } from "@react-three/drei";
import SafeEnvironment from "@/components/SafeEnvironment";
import * as THREE from "three";
import { faultGroups, groupOfChain, marginHeat, type PartGroup } from "@/lib/heatmap";

export const HEATMAP_MODEL: Record<string, string> = {
  "912": "/models/rotax-style-912-boxer-uav-engine.glb",
  "914": "/models/uav-engine-914.glb",
  "915": "/models/rotax-style-915-turbo-uav-engine.glb",
  "916": "/models/rotax-916-engine.glb",
};
const modelFor = (engine: string) => HEATMAP_MODEL[/(\d{3})/.exec(engine)?.[1] ?? ""] ?? HEATMAP_MODEL["914"];

export type Margins = { cht?: number; egt?: number; oil_temp?: number };
type Tintable = THREE.Mesh & { material: THREE.MeshStandardMaterial };
type Part = { mesh: Tintable; group: PartGroup; color: THREE.Color; emissive: THREE.Color };

const HEAT_MIX = 0.6;

function Model({ engine, margins, faultsPresent }: { engine: string; margins?: Margins; faultsPresent?: string[] }) {
  const { scene } = useGLTF(modelFor(engine));
  const faults = useMemo(() => faultGroups(faultsPresent), [faultsPresent]);
  const faultsRef = useRef(faults);
  faultsRef.current = faults;

  // useGLTF caches the parsed scene and clone() shares materials with it, so clone both
  // before tinting (same reason as EngineViewer912). Done once per scene, never per frame.
  const { root, parts } = useMemo(() => {
    const root = scene.clone(true);
    const parts: Part[] = [];
    root.traverse((o) => {
      if (!(o instanceof THREE.Mesh) || Array.isArray(o.material)) return;
      o.material = o.material.clone();
      const m = o.material as THREE.MeshStandardMaterial;
      if (!m.color || !m.emissive) return;
      const names: string[] = [];
      for (let n: THREE.Object3D | null = o; n; n = n.parent) names.push(n.name);
      parts.push({ mesh: o as Tintable, group: groupOfChain(names), color: m.color.clone(), emissive: m.emissive.clone() });
    });
    return { root, parts };
  }, [scene]);

  useEffect(() => () => parts.forEach((p) => p.mesh.material.dispose()), [parts]);

  const invalidate = useThree((s) => s.invalidate);
  // Re-tint on value change only.
  useEffect(() => {
    const heat = { cylinder: marginHeat(margins?.cht), exhaust: marginHeat(margins?.egt), oil: marginHeat(margins?.oil_temp) } as Partial<Record<PartGroup, ReturnType<typeof marginHeat>>>;
    for (const p of parts) {
      const h = heat[p.group];
      if (h) p.mesh.material.color.copy(p.color).lerp(new THREE.Color(h[0], h[1], h[2]), HEAT_MIX);
      else p.mesh.material.color.copy(p.color);
    }
    invalidate();
  }, [parts, invalidate, margins?.cht, margins?.egt, margins?.oil_temp]);
  useEffect(() => { invalidate(); }, [faults, invalidate]); // one last frame clears a glow when faults go away

  const reduced = useMemo(() => typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches, []);
  const glow = useMemo(() => new THREE.Color(1, 0.05, 0.02), []);
  useFrame(({ clock }) => {
    const fg = faultsRef.current;
    const k = reduced ? 0.6 : 0.2 + 0.6 * (0.5 + 0.5 * Math.sin(clock.elapsedTime * 2 * Math.PI * 1.2));
    for (const p of parts) {
      const on = fg.has(p.group);
      p.mesh.material.emissive.copy(p.emissive);
      if (on) p.mesh.material.emissive.lerp(glow, k);
    }
  });

  return <primitive object={root} />;
}

// r3f creates its renderer asynchronously, so a missing WebGL context is an uncaught rejection no
// error boundary sees. Probe once before mounting the Canvas (this module is client-only).
function hasWebGL() {
  const c = document.createElement("canvas");
  const gl = c.getContext("webgl2") || c.getContext("webgl");
  gl?.getExtension("WEBGL_lose_context")?.loseContext(); // do not leave a live context behind
  return !!gl;
}

export default function EngineHeatmapCanvas(props: { engine: string; margins?: Margins; faultsPresent?: string[] }) {
  const [ok] = useState(hasWebGL);
  if (!ok) return <div className="flex h-full items-center justify-center text-xs opacity-70">3D view unavailable</div>;
  return (
    <Canvas frameloop={faultGroups(props.faultsPresent).size ? "always" : "demand"} camera={{ fov: 40, position: [3.2, 2.2, 4.2] }} dpr={[1, 2]} className="block h-full w-full">
      <ambientLight intensity={0.4} />
      <directionalLight position={[5, 8, 5]} intensity={2} />
      <Suspense fallback={null}>
        <Bounds fit clip observe margin={1.1}>
          <Center><Model {...props} /></Center>
        </Bounds>
        <SafeEnvironment preset="city" environmentIntensity={1} />
      </Suspense>
      <OrbitControls enablePan={false} />
    </Canvas>
  );
}
