import { Dithering } from "@paper-design/shaders-react";

export default function Dither() {
  return (
    <Dithering colorBack="#00000000" colorFront="#5e3310" shape="warp" type="4x4" size={3} speed={0.25} scale={1.2}
      minPixelRatio={1} maxPixelCount={900_000} style={{ width: "100%", height: "100%" }} />
  );
}
