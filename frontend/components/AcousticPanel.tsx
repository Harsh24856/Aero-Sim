"use client";
import { memo, useCallback, useEffect, useRef, useState } from "react";
import { estimateRpm, misfireScore, MISFIRE_THRESHOLD } from "@/lib/acoustic";
import { gateWindow, MIN_CONFIDENCE } from "@/lib/acousticGate";

export { MIN_CONFIDENCE } from "@/lib/acousticGate";
const FFT_SIZE = 16384; // the estimator collapses at small sizes
const MIC_MS = 250, FILE_MS = 1000;

type Reading = { rpm: number; confidence: number } | null;

// Mic or audio file -> one AnalyserNode -> RPM / misfire estimate, compared with the twin's RPM.
function AcousticPanel({ twinRpm, cylinders }: { twinRpm: number | undefined; cylinders: number }) {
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
      const score = est && est.confidence >= MIN_CONFIDENCE ? misfireScore(mag, ctx.sampleRate, FFT_SIZE, est.rpm, cylinders) : 0;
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
    return { ctx, analyser }; // caller registers ctx in res only after its generation check
  }

  async function startMic() {
    stop();
    setError(null);
    const my = gen.current;
    let stream: MediaStream | undefined;
    let ctx: AudioContext | undefined;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      if (my !== gen.current) { stream.getTracks().forEach((t) => t.stop()); return; }
      const s = setup();
      ctx = s.ctx;
      res.current.stream = stream;
      res.current.ctx = ctx;
      ctx.createMediaStreamSource(stream).connect(s.analyser); // not routed to speakers: no feedback
      setListening(true);
      run(ctx, s.analyser, MIC_MS);
    } catch {
      if (my !== gen.current) { stream?.getTracks().forEach((t) => t.stop()); ctx?.close().catch(() => {}); return; }
      stream?.getTracks().forEach((t) => t.stop());
      ctx?.close().catch(() => {});
      stop();
      setError("Microphone blocked. Use an audio file instead.");
    }
  }

  async function startFile(file: File) {
    stop();
    setError(null);
    const my = gen.current;
    let ctx: AudioContext | undefined;
    try {
      const bytes = await file.arrayBuffer();
      if (my !== gen.current) return;
      const s = setup();
      ctx = s.ctx;
      const buf = await ctx.decodeAudioData(bytes);
      if (my !== gen.current) { ctx.close().catch(() => {}); return; }
      res.current.ctx = ctx;
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(s.analyser);
      s.analyser.connect(ctx.destination); // same analysed path, audible to the judge
      src.onended = stop;
      res.current.src = src;
      await ctx.resume();
      if (my !== gen.current) return; // stop() already closed ctx via res
      src.start();
      setListening(true);
      run(ctx, s.analyser, FILE_MS);
    } catch {
      if (my !== gen.current) { ctx?.close().catch(() => {}); return; }
      ctx?.close().catch(() => {});
      stop();
      setError("Could not decode that audio file");
    }
  }

  const delta = reading && twinRpm !== undefined ? Math.round(reading.rpm - twinRpm) : null;
  const btn = "border border-[#4c3025] min-h-9 rounded-md px-3 py-1.5 text-[12px] text-[#e68450] hover:bg-[#2a201b]";
  return (
    <aside className="panel-shell p-4" aria-label="Acoustic diagnosis">
      <div className="text-[11px] uppercase tracking-[0.11em] text-[#bca18e]">Acoustic diagnosis</div>
      <div className="mt-1.5 flex flex-wrap items-center gap-1">
        <button type="button" className={btn} onClick={listening ? stop : startMic}>{listening ? "Stop" : "Listen (mic)"}</button>
        <label className={`${btn} inline-flex cursor-pointer items-center focus-within:outline-2 focus-within:outline-tertiary`}>
          Analyse audio file
          <input type="file" accept="audio/*,video/*" className="sr-only"
            onChange={(e) => { const f = e.target.files?.[0]; if (f) startFile(f); e.target.value = ""; }} />
        </label>
      </div>
      <div aria-live="polite" className="mt-1.5 text-[12px] text-[#d9c4b4]">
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
      <div className="mt-1 text-[11px] text-[#aa8f7f]">The propeller (gear ratio 2.4286) adds its own tone.</div>
    </aside>
  );
}

export default memo(AcousticPanel);
