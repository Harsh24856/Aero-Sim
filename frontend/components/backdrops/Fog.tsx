import { useEffect, useRef } from "react";
import { Camera, Color, Mesh, PlaneGeometry, Scene, ShaderMaterial, Vector2, Vector3, WebGLRenderer } from "three";
import FOG from "vanta/dist/vanta.fog.min";

// Only what the fog uses, so the rest of three stays out of this chunk.
const THREE = { Camera, Color, Mesh, PlaneGeometry, Scene, ShaderMaterial, Vector2, Vector3, WebGLRenderer };

export default function Fog() {
  const el = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const fx = FOG({
      el: el.current, THREE, mouseControls: false, touchControls: false,
      highlightColor: 0xff9a3c, midtoneColor: 0x9a4312, lowlightColor: 0x2a1408, baseColor: 0x120d0a,
      blurFactor: 0.55, speed: 0.6, zoom: 0.7, scale: 3,
    });
    return () => {
      // Vanta drops its renderer without freeing it, which would leak the WebGL context.
      const renderer = fx.renderer;
      fx.destroy();
      renderer?.dispose();
      renderer?.forceContextLoss();
    };
  }, []);
  return <div ref={el} className="absolute inset-0" />;
}
