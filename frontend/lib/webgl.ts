/** Probe once before mounting a canvas: three and r3f create their renderer in ways an
 *  error boundary does not see, so a missing context must be found first. */
export function hasWebGL(): boolean {
  const c = document.createElement("canvas");
  const gl = c.getContext("webgl2") || c.getContext("webgl");
  gl?.getExtension("WEBGL_lose_context")?.loseContext(); // do not leave a live context behind
  return !!gl;
}
