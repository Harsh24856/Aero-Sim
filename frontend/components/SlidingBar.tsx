import { useRef, useState, type CSSProperties } from "react";

export type SliderProps = {
  label: string;
  value: number;
  onChange: (value: number) => void;
  min?: number;
  max?: number;
  step?: number;
  format?: (v: number) => string;
  disabled?: boolean;
};

const SEGMENTS = 36;
const GAP = 3;
const SEG = `calc((100% - ${(SEGMENTS - 1) * GAP}px) / ${SEGMENTS})`;
const CELLS = `repeating-linear-gradient(to right, #000 0 ${SEG}, transparent 0 calc(${SEG} + ${GAP}px))`;
const HEAT = "linear-gradient(90deg, #ff971e, #ff5b1c 50%, #ed3919)";
// The bar glides to its value in CSS, so a move costs one React render, not one per frame.
const GLIDE = "160ms cubic-bezier(0.22, 1, 0.36, 1)";

/** Pointer, keyboard and ARIA behaviour shared by both looks below. */
function useSlider({ label, value, onChange, min = 0, max = 100, step = 1, format = (v) => String(Math.round(v)), disabled }: SliderProps) {
  const rect = useRef<DOMRect | null>(null);
  const [active, setActive] = useState(false);
  const commit = (raw: number) => {
    const v = Math.min(max, Math.max(min, Math.round((raw - min) / step) * step + min));
    if (v !== value) onChange(v);
  };
  const fromX = (x: number) => {
    const r = rect.current;
    if (r) commit(min + ((x - r.left) / r.width) * (max - min));
  };
  const end = () => { rect.current = null; setActive(false); };
  return {
    active,
    fraction: Math.min(1, Math.max(0, (value - min) / (max - min || 1))),
    text: format(value),
    ends: [format(min), format(max)],
    bind: {
      role: "slider",
      tabIndex: disabled ? -1 : 0,
      "aria-label": label,
      "aria-valuemin": min,
      "aria-valuemax": max,
      "aria-valuenow": value,
      "aria-valuetext": format(value),
      "aria-disabled": disabled,
      onPointerDown: disabled ? undefined : (e: React.PointerEvent<HTMLDivElement>) => {
        e.currentTarget.setPointerCapture(e.pointerId);
        rect.current = e.currentTarget.getBoundingClientRect();
        setActive(true);
        fromX(e.clientX);
      },
      onPointerMove: (e: React.PointerEvent<HTMLDivElement>) => fromX(e.clientX),
      onPointerUp: end,
      onPointerCancel: end,
      onKeyDown: disabled ? undefined : (e: React.KeyboardEvent<HTMLDivElement>) => {
        const s = e.shiftKey ? step * 10 : step;
        const next = ({ ArrowRight: value + s, ArrowUp: value + s, ArrowLeft: value - s, ArrowDown: value - s, Home: min, End: max } as Record<string, number>)[e.key];
        if (next !== undefined) { e.preventDefault(); commit(next); }
      },
    },
  };
}

const track: CSSProperties = { touchAction: "none" };

/** The segmented bar: throttle and speed target. */
export function SlidingBar(props: SliderProps) {
  const { bind, fraction, text, ends } = useSlider(props);
  const cells: CSSProperties = { maskImage: CELLS, WebkitMaskImage: CELLS };
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-xs font-semibold uppercase tracking-[0.1em] text-[#e8dcd0]">{props.label}</span>
        <span className="font-mono text-lg font-semibold tabular-nums text-[#ff8050]">{text}</span>
      </div>
      <div {...bind} style={track}
        className={`h-8 rounded-md bg-[#140e0b] p-1 shadow-[inset_0_0_0_1px_#3a2a20] ${props.disabled ? "cursor-not-allowed opacity-50" : "cursor-pointer"}`}>
        <div className="relative h-full">
          <div className="absolute inset-0 bg-[#261b15]" style={cells} />
          <div className="absolute inset-0"
            style={{ ...cells, background: HEAT, clipPath: `inset(0 ${(100 * (1 - fraction)).toFixed(2)}% 0 0)`, transition: `clip-path ${GLIDE}` }} />
        </div>
      </div>
      <div className="flex justify-between font-mono text-xs text-[#a08e7f]"><span>{ends[0]}</span><span>{ends[1]}</span></div>
    </div>
  );
}

/** The small bar with a thumb: the engine inputs. */
export function InputBar(props: SliderProps) {
  const { bind, active, fraction, text } = useSlider(props);
  return (
    <div className="flex flex-col">
      <div className="flex items-baseline justify-between gap-2">
        <span className="truncate text-[11px] font-semibold uppercase tracking-[0.06em] text-[#e8dcd0]">{props.label}</span>
        <span className="shrink-0 font-mono text-xs font-semibold tabular-nums text-[#ff8050]">{text}</span>
      </div>
      <div {...bind} style={track} className={`relative h-7 rounded ${props.disabled ? "cursor-not-allowed opacity-50" : "cursor-pointer"}`}>
        <div className="absolute inset-x-0 top-1/2 h-1 -translate-y-1/2 overflow-hidden rounded-full bg-[#1f1611] shadow-[0_0_0_1px_#3a2a20]">
          <div className="h-full origin-left" style={{ background: HEAT, transform: `scaleX(${fraction})`, transition: `transform ${GLIDE}` }} />
        </div>
        <div className="absolute inset-0" style={{ transform: `translateX(${fraction * 100}%)`, transition: `transform ${GLIDE}` }}>
          <div className={`absolute left-0 top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#ff7a3c] transition-transform duration-200 ${active ? "scale-125" : ""}`}
            style={{ boxShadow: "0 0 0 3px rgba(255,97,27,0.2)" }} />
        </div>
      </div>
    </div>
  );
}
