import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import Lenis, { type LenisOptions } from "lenis";

gsap.registerPlugin(ScrollTrigger);

/** Smooth scroll driven by GSAP's clock, so scroll, tweens and ScrollTrigger share one frame. */
export function startLenis(options: LenisOptions = {}) {
  const lenis = new Lenis({ ...options, autoRaf: false });
  const tick = (t: number) => lenis.raf(t * 1000);
  lenis.on("scroll", ScrollTrigger.update);
  gsap.ticker.add(tick);
  gsap.ticker.lagSmoothing(0);
  return {
    lenis,
    stop() {
      gsap.ticker.remove(tick);
      lenis.destroy();
    },
  };
}

/** Raises each [data-reveal] block once as it scrolls into view. Blocks already on screen
 *  are left alone, so nothing the reader can see is ever hidden and shown again. */
export function startReveals() {
  const below = gsap.utils.toArray<HTMLElement>("[data-reveal]")
    .filter((el) => el.getBoundingClientRect().top > innerHeight * 0.92);
  if (!below.length) return () => {};
  const ctx = gsap.context(() => {
    gsap.set(below, { autoAlpha: 0, y: 28 });
    ScrollTrigger.batch(below, {
      start: "top 90%",
      once: true,
      onEnter: (els) => gsap.to(els, { autoAlpha: 1, y: 0, duration: 0.7, ease: "power3.out", stagger: 0.08 }),
    });
  });
  return () => ctx.revert();
}

export { ScrollTrigger };
