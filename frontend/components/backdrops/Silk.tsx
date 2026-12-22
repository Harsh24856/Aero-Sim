import { ShaderGradient, ShaderGradientCanvas } from "@shadergradient/react";

// lightType "3d": the "env" light would download an HDR from the library's own host.
export default function Silk() {
  return (
    <ShaderGradientCanvas pixelDensity={1} fov={45} pointerEvents="none" lazyLoad={false} style={{ position: "absolute", inset: 0 }}>
      <ShaderGradient type="waterPlane" animate="on" uSpeed={0.12} uStrength={2.4} uDensity={1.1} uFrequency={0}
        color1="#ff7a1a" color2="#4a1d08" color3="#0b0908" lightType="3d" brightness={0.9} grain="off"
        cDistance={3.4} cPolarAngle={105} cAzimuthAngle={180} positionX={0} positionY={0.6} rotationX={0} rotationY={8} rotationZ={48} />
    </ShaderGradientCanvas>
  );
}
