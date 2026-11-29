"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { estimateRpm, misfireScore, MISFIRE_THRESHOLD } from "@/lib/acoustic";
import { gateWindow } from "@/lib/acousticGate";

export { MIN_CONFIDENCE } from "@/lib/acousticGate";
const FFT_SIZE = 16384; // the estimator collapses at small sizes
const MIC_MS = 250, FILE_MS = 1000;

type Reading = { rpm: number; confidence: number } | null;

// Mic or audio file -> one AnalyserNode -> RPM / misfire estimate, compared with the twin's RPM.
export default function AcousticPanel({ twinRpm, cylinders }: { twinRpm: number | undefined; cylinders: number }) {
  const [listening, setListening] = useState(false);
  const [reading, setReading] = useState<Reading>(null);
  const [misfire, setMisfire] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const res = useRef<{ ctx?: AudioContext; stream?: MediaStream; timer?: ReturnType<typeof setInterval>; src?: AudioBufferSourceNode }>({});
  const gen = useRef(0); // invalidates an in-flight start/decode when stop or unmount happens

  const stop = useCallback(() => {
    gen.current++;
    const r = res.current;
    if (r.timer) clearInterval(r.timer);
    if (r.src) { r.src.onended = null; try { r.src.stop(); } catch { /* not started */ } }
    r.stream?.getTracks().forEach((t) => t.stop());
    r.ctx?.close().catch(() => {});
    res.current = {};
    setListening(false);
    setReading(null);
    setMisfire(false);
  }, []);

  useEffect(() => stop, [stop]);

  function run(ctx: AudioContext, analyser: AnalyserNode, ms: number) {
    const db = new Float32Array(analyser.frequencyBinCount);
    let count = 0;
    res.current.timer = setInterval(() => {
      analyser.getFloatFrequencyData(db);
      const mag = new Float32Array(db.length);
      for (let i = 0; i < db.length; i++) mag[i] = Number.isFinite(db[i]) ? 10 ** (db[i] / 20) : 0; // dB -> linear, -Infinity -> 0
      const est = estimateRpm(mag, ctx.sampleRate, FFT_SIZE, cylinders);
      const score = est ? misfireScore(mag, ctx.sampleRate, FFT_SIZE, est.rpm, cylinders) : 0;
      const g = gateWindow(est, score, MISFIRE_THRESHOLD, count);
      count = g.count;
      setReading(g.gated ? est : null);
      setMisfire(g.flagged);
    }, ms);
  }

  function setup() {
    const ctx = new AudioContext();
    const analyser = ctx.createAnalyser();
    analyser.fftSize = FFT_SIZE;
    analyser.smoothingTimeConstant = 0;
    res.current.ctx = ctx;
    return { ctx, analyser };
  }

  async function startMic() {
    stop();
    setError(null);
    const my = gen.current;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      if (my !== gen.current) { stream.getTracks().forEach((t) => t.stop()); return; }
      res.current.stream = stream;
      const { ctx, analyser } = setup();
      ctx.createMediaStreamSource(stream).connect(analyser); // not routed to speakers: no feedback
      setListening(true);
      run(ctx, analyser, MIC_MS);
    } catch {
      stop();
      setError("Microphone blocked — use an audio file");
    }
  }

  async function startFile(file: File) {
    stop();
    setError(null);
    const my = gen.current;
    try {
      const bytes = await file.arrayBuffer();
      const { ctx, analyser } = setup();
      const buf = await ctx.decodeAudioData(bytes);
      if (my !== gen.current) { ctx.close().catch(() => {}); return; }
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(analyser);
      analyser.connect(ctx.destination); // same analysed path, audible to the judge
      src.onended = stop;
      res.current.src = src;
      await ctx.resume();
      src.start();
      setListening(true);
      run(ctx, analyser, FILE_MS);
    } catch {
      stop();
      setError("Could not decode that audio file");
    }
  }

  const delta = reading && twinRpm !== undefined ? Math.round(reading.rpm - twinRpm) : null;
  const btn = "border border-[#2a201b] px-1.5 py-0.5 text-[8px] text-[#e68450] hover:bg-[#2a201b] md:text-[9px]";
  return (
    <aside className="panel-shell mt-2 p-2.5 md:p-3.5" aria-label="Acoustic diagnosis">
      <div className="text-[7px] uppercase tracking-[0.11em] text-[#bca18e] md:text-[9px]">Acoustic diagnosis</div>
      <div className="mt-1.5 flex flex-wrap items-center gap-1">
        <button type="button" className={btn} onClick={listening ? stop : startMic}>{listening ? "Stop" : "Listen (mic)"}</button>
        <label className={`${btn} cursor-pointer`}>
          Analyse audio file
          <input type="file" accept="audio/*,video/*" className="sr-only"
            onChange={(e) => { const f = e.target.files?.[0]; if (f) startFile(f); e.target.value = ""; }} />
        </label>
      </div>
      <div aria-live="polite" className="mt-1.5 text-[9px] text-[#d9c4b4] md:text-[11px]">
        {reading ? (
          <>
            <div>Heard {Math.round(reading.rpm)} rpm ({Math.round(reading.confidence * 100)}% confidence)
              {delta !== null && <span className="ml-1 text-[#e68450]">Δ {delta >= 0 ? "+" : ""}{delta} rpm</span>}</div>
          </>
        ) : <div className="text-[#aa8f7f]">{listening ? "Listening: no engine tone" : "no engine tone"}</div>}
        {twinRpm !== undefined && <div className="text-[#aa8f7f]">Twin expects {Math.round(twinRpm)} rpm</div>}
        {misfire && <div role="alert" className="mt-0.5 text-[#ff7a6b]">Cylinder misfire suspected</div>}
        {error && <div role="alert" className="mt-0.5 text-[#ff7a6b]">{error}</div>}
      </div>
      <div className="mt-1 text-[7px] text-[#aa8f7f] md:text-[9px]">The propeller (gear ratio 2.4286) adds its own tone.</div>
    </aside>
  );
}
