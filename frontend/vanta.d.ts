declare module "vanta/dist/vanta.fog.min" {
  import type { WebGLRenderer } from "three";
  const FOG: (options: Record<string, unknown>) => { renderer: WebGLRenderer | null; destroy(): void };
  export default FOG;
}
