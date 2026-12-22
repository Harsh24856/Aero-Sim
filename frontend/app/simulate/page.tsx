"use client";

import dynamic from "next/dynamic";
import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams, useRouter } from "next/navigation";
import Sensr from "@/components/Sensr";
import Simulator, { type SimTelemetry, type ResumeState } from "@/components/Simulator";
import Meters from "@/components/Meters";
import { ENGINE_INPUTS, type RawTelemetry, knotsToMps, mpsToKnots } from "@/lib/telemetry";
import { shouldForecast } from "@/lib/forecast";
import Diagnostics, { failureWindow, type AiResult, type Advisory, type Residuals, type LinkState, type SimStatus } from "@/components/Diagnostics";
import { envAt, eventRequest, eventsFor, getPreset, legAt, presetDuration } from "@/lib/missionPresets";
import { ArrowLeft, ArrowRight } from "lucide-react";
import Link from "next/link";
import { supabase } from "@/lib/supabase";
import { engineHoursOfWear, flightHours, formatSimClock, isV4Family, usesEngineHours } from "@/lib/timeScale";
import HealthVignette from "@/components/HealthVignette";
import SoundToggle from "@/components/SoundToggle";
import ScenarioPanel from "@/components/ScenarioPanel";
import type { V4Engine, V4Truth } from "@/lib/v4";
import { EngineSound } from "@/lib/engineSound";
import { API, WS_URL } from "@/lib/api";
import { throttle as atMostEvery } from "@/lib/throttle";
import { useStable } from "@/lib/useStable";

// Below the cockpit's first screen, so their code arrives after it.
const ForecastPanel = dynamic(() => import("@/components/ForecastPanel"));
const CopilotPanel = dynamic(() => import("@/components/CopilotPanel"));
const AcousticPanel = dynamic(() => import("@/components/AcousticPanel"));
const EngineHeatmap = dynamic(() => import("@/components/EngineHeatmap"));

// The backend sends 20 frames a second. The instruments redraw at half that, which is
// already faster than anyone reads a number.
const FRAME_MS = 100;
const post = (path: string, body: unknown) => fetch(`${API}${path}`, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});
const round = (v: number | undefined, digits: number) => (typeof v === "number" ? Number(v.toFixed(digits)) : undefined);


function SimulatePageInner() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const engineParam = searchParams.get("engine") ?? "";
  // Set by /telemetry/[id]'s "Continue Simulation" button, which has already
  // called POST /resume (restoring the backend twin's exact altitude/throttle/
  // airspeed/wear/RUL) and started the physics loop before navigating here. This
  // page must therefore ADOPT that state rather than begin a fresh takeoff.
  const isResume = searchParams.get("resumed") === "1";
  // Mission profile (PS section E). A resumed session never plays a profile:
  // resuming must adopt the stored state, and a profile would immediately
  // overwrite it - the same class of bug the auto-climb guard above fixes.
  const preset = isResume ? null : getPreset(searchParams.get("preset"));

  // Simulating requires being signed in - null while the initial session check is
  // still in flight (so Start does not briefly appear usable before we actually
  // know), then true/false once resolved.
  const [isSignedIn, setIsSignedIn] = useState<boolean | null>(null);
  useEffect(() => {
    supabase.auth.getSession().then(({ data }) => setIsSignedIn(!!data.session));
    const { data: listener } = supabase.auth.onAuthStateChange((_event, session) => {
      setIsSignedIn(!!session);
    });
    return () => listener.subscription.unsubscribe();
  }, []);

  // Keep the backend on the engine this page shows. /engine's Select button calls
  // /select_engine before navigating here, but a direct link, a bookmark, a refresh
  // or the footer "Live Cockpit" link did not - and the twin then flew whichever
  // engine was selected last (found in testing: a 915 run recorded under the 914
  // cockpit). Never while resuming, and never over a session that is running.
  useEffect(() => {
    if (isResume || !engineParam) return;
    (async () => {
      try {
        const st = await fetch(`${API}/state`).then((r) => r.json());
        if (!st.running && st.engine_model !== engineParam) {
          await fetch(`${API}/select_engine`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ engine_model: engineParam }),
          });
        }
      } catch {
        // Backend down - the cockpit already reports that on its own.
      }
    })();
  }, [engineParam, isResume]);

  // 35% - a realistic post-run-up idle/taxi setting, and critically ABOVE the
  // training data's throttle minimum of 0.118. The previous 5% default sat
  // entirely outside the AI's training distribution (0% of training rows are
  // below 0.10 throttle), which made every prediction an extrapolation.
  const [throttle, setThrottle] = useState(35);
  // 35 m/s = SPEED_MIN, the stall floor the simulator enforces in manual flight
  // (Simulator.tsx). The old 30 m/s default sat BELOW that floor, so the speed
  // slider opened with its readout and its thumb disagreeing - the thumb pinned
  // at the floor while the output showed a value the control could not express.
  const [airspeedTarget, setAirspeedTarget] = useState(35); // m/s
  const onTargetKnotsChange = useCallback((kt: number) => setAirspeedTarget(knotsToMps(kt)), []);
  const [started, setStarted] = useState(false);
  const [paused, setPaused] = useState(false);
  // Frames arrive only while the backend is flying. A live feed on a page that has not
  // started a flight means one is already running (another tab, a script):
  // say so instead of "click Start". Once this page starts a flight, trailing frames
  // after its own Stop must not read as someone else's.
  const [feedLive, setFeedLive] = useState(false);
  const everStartedRef = useRef(false);
  useEffect(() => { flyingRef.current = started && !paused; }, [started, paused]);
  const [liveTelemetry, setLiveTelemetry] = useState<SimTelemetry | null>(null);
  const [aiResult, setAiResult] = useState<AiResult | null>(null);
  const [advisory, setAdvisory] = useState<Advisory | null>(null);
  const [residuals, setResiduals] = useState<Residuals | null>(null);
  // Safety net: the WebSocket link to main.py and the backend's own health block.
  const [link, setLink] = useState<LinkState>("connecting");
  const [simStatus, setSimStatus] = useState<SimStatus | null>(null);
  const [legIndex, setLegIndex] = useState(0);
  // Mission autopilot. Engaged by default for a profile run; the pilot can hand
  // themselves the controls at any moment, and once disengaged the profile stops
  // commanding anything - taking over must actually mean taking over.
  const [autopilotOn, setAutopilotOn] = useState(true);
  // Simulated time at which the profile's clock starts.
  //
  // main.py fast-forwards the first 128 simulated seconds so the AI's window
  // fills without waiting 128 real ones. rawTelemetry.time therefore leaps
  // during warmup, and keying legs straight off it burned through the opening
  // legs of every profile in a few real seconds - a High Altitude run reached
  // leg 3 of 3 in about twenty. The profile clock starts when the AI goes live,
  // so each leg gets the duration it asks for.
  const missionT0 = useRef<number | null>(null);
  const [rawTelemetry, setRawTelemetry] = useState<RawTelemetry | null>(null);
  // Physics generation of the live twin, from the telemetry itself - available even
  // when the AI service is down and there is no ai.model_version to read.
  const livePhysicsVersion = (rawTelemetry as { physics_version?: string } | null)?.physics_version;
  const canLive = started && (rawTelemetry as { data_source?: string } | null)?.data_source === "can";
  // v4 "Inputs to the engine": what the pilot set, shown over the frame's value until the
  // frame catches up, so a slider doesn't jump back while its /params post is in flight.
  // Before a flight the values come from the chosen engine (GET /scenarios, via
  // ScenarioPanel), so the panel is there from page load. A mission's own inputs (its
  // hot day, say) are preloaded as overrides; /start carries them all to the fresh engine.
  const [inputOverride, setInputOverride] = useState<RawTelemetry>({});
  const [preInputs, setPreInputs] = useState<RawTelemetry | null>(null);
  useEffect(() => {
    if (!started) setInputOverride(preset ? (envAt(preset, 0) as RawTelemetry) : {});
  }, [started, preset]);
  const liveInputs = started && isV4Family(livePhysicsVersion) && rawTelemetry
    ? Object.fromEntries([...ENGINE_INPUTS.map((f) => f.key), "oil_thermostat_open"].map((k) => [k, rawTelemetry[k as keyof RawTelemetry]])) as RawTelemetry
    : null;
  const baseInputs = liveInputs ?? preInputs;
  const engineInputs = useStable<RawTelemetry | null>(baseInputs ? { ...baseInputs, ...inputOverride } : null);
  const applyInputs = useCallback((inputs: RawTelemetry) => {
    if (Object.keys(inputs).length === 0) return;
    setInputOverride((o) => ({ ...o, ...inputs }));
    post("/params", inputs).catch(() => {});
  }, []);
  const onEngineInputChange = useCallback((key: keyof RawTelemetry, value: number | boolean) => applyInputs({ [key]: value }), [applyInputs]);
  // v3 "flight time" is the engine hour meter: wear x TBO, exactly TBO minus the true
  // RUL. A per-session delta was tried first and read 0.0 h - its baseline was taken
  // from the previous flight's last frame (higher wear) before the new twin's first
  // frame arrived. The meter needs no baseline and matches the mission report.
  const liveWear = (rawTelemetry as { wear?: number } | null)?.wear;
  const liveTbo = (rawTelemetry as { tbo_hours?: number } | null)?.tbo_hours;
  // physics v4: the engine being flown and the injected truth ride in every frame.
  const liveFrame = rawTelemetry as unknown as Record<string, unknown> | null;
  const liveTruth = useStable((liveFrame?.truth as V4Truth | undefined) ?? null);
  const liveEngine = useStable((liveFrame?.engine as V4Engine | undefined) ?? null);
  const applicableFaults = useStable(liveFrame?.applicable_faults as string[] | undefined);
  // The twin chart plots one point per flight second; it needs no more frames than that.
  const flightSecond = typeof rawTelemetry?.time === "number" ? Math.floor(rawTelemetry.time) : undefined;
  const chartFrame = useRef<{ second: number | undefined; frame: Record<string, unknown> | null }>({ second: undefined, frame: null });
  if (chartFrame.current.second !== flightSecond) chartFrame.current = { second: flightSecond, frame: liveFrame };
  // A saved engine chosen in ScenarioPanel: /start continues it from its hour meter.
  const [savedEngineId, setSavedEngineId] = useState<number | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  // Read by the WebSocket watchdog, which lives in a mount-once effect.
  const flyingRef = useRef(false);
  // A flight can also end ITSELF: main.py stops the loop and closes the run when
  // health sits at 0% for 20 s straight (an engine failure). Held in a ref because
  // the WebSocket lives in a mount-once effect, which would otherwise capture the
  // handler from the very first render and read stale telemetry out of it.
  const onEngineFailureRef = useRef<((simId: number | null, window: string) => void) | null>(null);

  // ---- engine sound (lib/engineSound.ts) ----
  // Created lazily inside a click (browsers block audio until a user gesture).
  // Mute and volume persist per browser; every storage access is guarded.
  const soundRef = useRef<EngineSound | null>(null);
  const [soundMuted, setSoundMuted] = useState(false);
  const [soundVolume, setSoundVolume] = useState(0.6);
  useEffect(() => {
    try {
      const m = localStorage.getItem("aero.sound.muted");
      const v = localStorage.getItem("aero.sound.volume");
      if (m !== null) setSoundMuted(m === "1");
      if (v !== null && Number.isFinite(Number(v))) setSoundVolume(Math.min(1, Math.max(0, Number(v))));
    } catch { /* storage unavailable - defaults */ }
  }, []);
  useEffect(() => {
    soundRef.current?.setMuted(soundMuted);
    try { localStorage.setItem("aero.sound.muted", soundMuted ? "1" : "0"); } catch { /* ignore */ }
  }, [soundMuted]);
  useEffect(() => {
    soundRef.current?.setVolume(soundVolume);
    try { localStorage.setItem("aero.sound.volume", String(soundVolume)); } catch { /* ignore */ }
  }, [soundVolume]);
  const ensureSound = useCallback(async () => {
    try {
      if (!soundRef.current) soundRef.current = new EngineSound();
      soundRef.current.setVolume(soundVolume);
      soundRef.current.setMuted(soundMuted);
      await soundRef.current.start();
    } catch {
      // Audio is a nicety - never let it break Start.
    }
  }, [soundMuted, soundVolume]);
  useEffect(() => () => soundRef.current?.dispose(), []);

  // Non-null once the backend's restored state has been read back. Passed to the
  // Simulator as its FIRST-render initial state, which is why the simulator is
  // withheld from the tree until this resolves (see resumePending below) - the
  // component seeds its physics refs from it, and useRef only honours the value
  // it is given on the very first render.
  const [resumeInit, setResumeInit] = useState<ResumeState | null>(null);
  // True from mount until the /resume handshake above has either succeeded or
  // been ruled out. Rendering the simulator during this window would mount it
  // with fresh-takeoff defaults, which is precisely what must not happen.
  const [resumePending, setResumePending] = useState(isResume);

  // Reads the ALREADY-RESTORED state straight back off the backend rather than
  // passing it through the URL: /state's params are the physics twin's own live
  // values, so there is no way for them to disagree with what /resume actually
  // restored. Deliberately does NOT call /start - /resume already set
  // session_active and launched the simulation loop, and a /start here would at
  // best be a no-op ("already_running") and at worst re-enter the fresh-session
  // branch and discard the restored twin.
  useEffect(() => {
    if (!isResume) return;
    let cancelled = false;
    // Hard deadline on the handshake. Without it a backend that accepts the
    // connection but never answers leaves this page stranded on "Restoring flight
    // state..." with no way forward - strictly worse than the fresh-start UI it is
    // standing in for. Aborting falls through to that UI instead.
    const abort = new AbortController();
    const deadline = setTimeout(() => abort.abort(), 4000);
    (async () => {
      try {
        const res = await fetch(`${API}/state`, { signal: abort.signal });
        const s = await res.json();
        if (cancelled) return;
        // running === false means there is no resumed session to adopt (a stale
        // ?resumed=1 URL, a reloaded tab, a backend restarted since). Fall back
        // to the normal "click Start for a fresh flight" UI rather than pretending.
        if (s?.running && s.params) {
          setThrottle(Math.round((s.params.throttle ?? 0.35) * 100));
          setAirspeedTarget(s.params.airspeed ?? 30);
          setResumeInit({
            altitude: s.params.altitude ?? 0,
            speed: s.params.airspeed ?? 0,
            pitch: s.params.aoa ?? 0,
          });
          everStartedRef.current = true;
          setStarted(true);
        }
      } catch {
        // Backend unreachable, or the deadline above fired - same graceful
        // degradation as everywhere else on this page.
      } finally {
        clearTimeout(deadline);
        if (!cancelled) setResumePending(false);
      }
    })();
    return () => { cancelled = true; clearTimeout(deadline); abort.abort(); };
  }, [isResume]);

  // Set only by an explicit Stop (never by Pause) - showing this is what makes
  // Stop feel genuinely different from Pause, and confirms the run was actually
  // persisted rather than just leaving the UI silently reset to "waiting".
  const [stoppedSummary, setStoppedSummary] = useState<{
    healthPercent: number | null;
    rulPercent: number | null;
    engineHours: number | null;   // v3: engine hour meter at stop (wear x TBO)
    simSeconds: number;   // actual simulated flight time (rawTelemetry.time), not
                          // wall-clock testing time - meaningless numbers otherwise,
                          // since a 20-real-second test session should read as real
                          // equivalent flight hours, not literally "20 seconds"
    outcome: string;
    simulationId?: number | null;
  } | null>(null);

  // main.py already merges the AI service's response into every WebSocket
  // broadcast (see main.py's simulation_loop) - this just reads that 'ai' field
  // back out, so Diagnostics can show the REAL model output, not a placeholder.
  //
  // SAFETY NET: the socket reconnects on its own with backoff (0.5 s doubling to 5 s),
  // so a backend restart or a dropped connection recovers without a page reload. A
  // frame that fails to parse is skipped rather than throwing inside onmessage. And
  // the AI panel follows the payload's "ai" key exactly, including null, so a stale
  // "AI service unavailable" can never outlive the session that produced it.
  useEffect(() => {
    let closedByPage = false;
    let retry = 0;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let lastFrame = Date.now();
    let lastFeed = 0;
    // Each frame carries the whole state, so showing only the newest one loses nothing.
    // The AI, advisory and residual blocks change once a second: keep the old object
    // while its content is the same, and their panels stay still.
    const keep = <T,>(next: T) => (prev: T) => (JSON.stringify(prev) === JSON.stringify(next) ? prev : next);
    const show = atMostEvery<Record<string, unknown>>(FRAME_MS, (data) => {
      if ("ai" in data) setAiResult(keep((data.ai as AiResult | null) ?? null));
      if (data.advisory) setAdvisory(keep<Advisory | null>(data.advisory as Advisory));
      if ("residuals" in data) setResiduals(keep((data.residuals as Residuals | null) ?? null));
      // The loop lag moves on every frame and no panel shows it.
      if (data.sim_status) setSimStatus(keep<SimStatus | null>({ ...(data.sim_status as SimStatus), loop_lag_ms: 0 }));
      setRawTelemetry(data as unknown as RawTelemetry);   // full payload - all raw features for Sensr
    });

    const connect = () => {
      setLink((l) => (l === "open" ? "connecting" : l));
      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;
      ws.onopen = () => { retry = 0; lastFrame = Date.now(); setLink("open"); };
      ws.onmessage = (event) => {
        let data: Record<string, unknown>;
        try {
          data = JSON.parse(event.data);
        } catch {
          return;   // one bad frame must not take the cockpit down
        }
        lastFrame = Date.now();
        setLink((l) => (l === "open" ? l : "open"));
        // The first frame after connecting can be the last flight's closing reading.
        if (data.running !== false) { lastFeed = lastFrame; setFeedLive(true); }
        show(data);
        const st = data.sim_status as SimStatus | undefined;
        if (st?.shutdown_reason === "engine_failure") {
          onEngineFailureRef.current?.(st.closed_simulation_id ?? null, failureWindow(st));
        }
      };
      ws.onerror = () => { /* onclose follows and handles the retry */ };
      ws.onclose = () => {
        if (closedByPage) return;
        setLink("lost");
        const delay = Math.min(5000, 500 * 2 ** retry);
        retry += 1;
        timer = setTimeout(connect, delay);
      };
    };
    connect();

    // A socket can stay "open" while nothing arrives (a half-dead connection, a backend
    // that dropped this client). No frame for 4 s while flying: show it; for 8 s: close
    // the socket ourselves so onclose reconnects. Idle (not flying) sends no frames, so
    // only act while a flight is live.
    const watchdog = setInterval(() => {
      if (Date.now() - lastFeed > 2000) setFeedLive(false);
      const ws = wsRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN || !flyingRef.current) { lastFrame = Date.now(); return; }
      const silent = Date.now() - lastFrame;
      if (silent > 8000) {
        lastFrame = Date.now();
        ws.close();
      } else if (silent > 4000) {
        setLink((l) => (l === "open" ? "stale" : l));
      }
    }, 1000);

    return () => {
      closedByPage = true;
      if (timer) clearTimeout(timer);
      show.cancel();
      clearInterval(watchdog);
      wsRef.current?.close();
    };
  }, []);

  // A crashed airframe is not a healthy engine, whatever the model last inferred from
  // its 128-sample window: that window describes the seconds BEFORE impact, so it keeps
  // reporting a nominal engine while the aircraft is wreckage. Health is forced to 0 for
  // as long as the crashed state stands, with the model's own number kept as
  // health_percent_raw - the same convention the takeoff hold uses, so nothing is hidden.
  const crashed = liveTelemetry?.status === "crashed";
  const aiForPanel = useMemo(() => {
    if (!crashed || !aiResult || aiResult.status !== "ok") return aiResult;
    return {
      ...aiResult,
      health_percent: 0,
      health_percent_raw: aiResult.health_percent,
      airframe_crashed: true,
    };
  }, [crashed, aiResult]);

  // Engine sound follows the physics stream while flying; pause/stop fade it out.
  useEffect(() => {
    const snd = soundRef.current;
    if (!snd) return;
    if (!started || paused) { if (snd.isRunning) snd.stop(); return; }
    if (!snd.isRunning) { void snd.start(); }
    const t = rawTelemetry as unknown as Record<string, unknown> | null;
    if (!t) return;
    const num = (k: string) => (typeof t[k] === "number" ? (t[k] as number) : NaN);
    const fm = aiResult?.status === "ok" ? aiResult.failure_modes : undefined;
    const maxKw = ({ Rotax_912_ULS: 73.5, Rotax_914_ULF: 84.8, Rotax_915_iS: 104, Rotax_916_iS: 117 } as Record<string, number>)[engineParam] ?? 85;
    snd.update({
      rpm: num("engine_rpm"),
      propRpm: num("prop_rpm"),
      throttle: num("throttle"),
      load: num("power_kw") / maxKw,
      airspeed: num("airspeed"),
      misfire: !!fm?.misfire?.present,
      instability: !!fm?.combustion_instability?.present,
    });
  }, [rawTelemetry, started, paused, aiResult, engineParam]);

  // Mission-profile leg advance. Keyed off rawTelemetry.time - the twin's own
  // simulated clock - not wall-clock, so a leg boundary stays correct even if
  // physics briefly falls behind real time. Setting throttle/airspeed here is
  // exactly what a human would do with the cockpit controls; nothing bypasses
  // the normal /params path.
  // Latch the profile's zero once the AI is producing output.
  useEffect(() => {
    if (!preset || !started) { return; }
    if (missionT0.current === null && aiResult?.status === "ok" && rawTelemetry?.time != null) {
      missionT0.current = rawTelemetry.time;
    }
  }, [preset, started, aiResult?.status, rawTelemetry?.time]);
  useEffect(() => { if (!started) missionT0.current = null; }, [started]);
  const sessionEngineHours = usesEngineHours(livePhysicsVersion) ? engineHoursOfWear(liveWear, liveTbo) : null;

  const missionElapsed =
    missionT0.current === null ? 0 : Math.max(0, (rawTelemetry?.time ?? 0) - missionT0.current);
  const activeLeg = preset ? legAt(preset, missionElapsed) : null;
  useEffect(() => {
    if (!preset || !autopilotOn || !started || paused || resumePending) return;
    const { leg, index } = legAt(preset, missionElapsed);
    if (index === legIndex) return;
    setLegIndex(index);
    setThrottle(Math.round(leg.throttle * 100));
    setAirspeedTarget(leg.airspeed);
    if (leg.env) applyInputs(leg.env as RawTelemetry);
  }, [preset, autopilotOn, started, paused, resumePending, missionElapsed, legIndex, applyInputs]);
  useEffect(() => { if (!started) setLegIndex(0); }, [started]);

  // Mission events: faults and sensor failures injected (and repaired) on the mission
  // clock. They belong to the scenario, not to who is flying, so they fire under manual
  // control too. Each fires once per flight.
  const firedEvents = useRef<Set<string>>(new Set());
  const [lastEvent, setLastEvent] = useState<string | null>(null);
  useEffect(() => { if (!started) { firedEvents.current = new Set(); setLastEvent(null); } }, [started]);
  const missionEvents = preset ? eventsFor(preset, engineParam) : [];
  const nextEvent = missionEvents.find((e) => !firedEvents.current.has(`${e.at}:${e.label}`));
  useEffect(() => {
    if (!preset || !started || paused || resumePending || missionT0.current === null) return;
    for (const e of eventsFor(preset, engineParam)) {
      const key = `${e.at}:${e.label}`;
      if (missionElapsed < e.at || firedEvents.current.has(key)) continue;
      firedEvents.current.add(key);
      setLastEvent(e.label);
      const { path, body } = eventRequest(e.action);
      post(path, body).catch(() => {});
    }
  }, [preset, started, paused, resumePending, missionElapsed, engineParam]);

  // Apply the opening leg's setpoints as soon as a profile run starts.
  useEffect(() => {
    if (!preset || !autopilotOn || !started || resumePending) return;
    const first = preset.legs[0];
    setThrottle(Math.round(first.throttle * 100));
    setAirspeedTarget(first.airspeed);
    // Intentionally only on transition into `started` for a profile run.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [preset, autopilotOn, started, resumePending]);

  const lastParams = useRef({ key: "", at: 0 });
  // AoA comes directly from Simulator's pitch (see Simulator.tsx's formatPitch -
  // altitude changes there produce a pitch angle, which IS our AoA). Forwarded to
  // the real backend alongside altitude/throttle/airspeed, throttled to match the
  // ~10/sec rate telemetry already arrives at.
  useEffect(() => {
    if (!started || paused || !liveTelemetry) return;
    // Never write params while a resume is still being read back - the values in
    // flight at that moment are the simulator's fresh-takeoff defaults, and
    // sending them would overwrite the very state we are about to adopt.
    if (resumePending) return;
    const params = {
      altitude: liveTelemetry.altitude,
      throttle: throttle / 100,
      airspeed: liveTelemetry.speed,
      aoa: liveTelemetry.pitch,
      // What the mission or the pilot set under "Inputs to the engine". Undefined
      // (dropped from the JSON) leaves the twin's value alone, so a v4 scenario keeps
      // its own day; v2/v3 twins start on a standard day anyway.
      isa_dev_c: inputOverride.isa_dev_c,
    };
    // In steady flight nothing changes ten times a second. Unchanged values still go out
    // once a second, so a backend that restarted or resumed gets them again.
    const key = JSON.stringify(params);
    if (key === lastParams.current.key && Date.now() - lastParams.current.at < 1000) return;
    lastParams.current = { key, at: Date.now() };
    post("/params", params).catch(() => {
      // Backend not running is not a reason to break the local simulator display.
    });
  }, [started, paused, liveTelemetry, throttle, resumePending, inputOverride.isa_dev_c]);

  // Simulating now requires being signed in - checked here (the actual
  // enforcement point) rather than only hiding/disabling the button, since a
  // disabled button alone would not stop a direct call to this handler. Not
  // signed in -> redirect to /login instead of starting anything, matching how
  // the login page itself already has a "browse without an account" escape
  // hatch for anyone who genuinely does not want to sign up.
  const [startError, setStartError] = useState<string | null>(null);
  const onStart = useCallback(async () => {
    const { data } = await supabase.auth.getSession();
    const userId = data.session?.user?.id ?? null;
    if (!userId) {
      router.push("/login");
      return;
    }
    setStartError(null);
    setStoppedSummary(null);   // dismiss any previous run's summary card
    void ensureSound();
    everStartedRef.current = true;
    setStarted(true);
    try {
      const res = await post("/start", { user_id: userId, ...(savedEngineId != null ? { engine_id: savedEngineId } : {}),
                                         inputs: inputOverride, ...(preset ? { mission: preset.id } : {}) });
      const json = await res.json().catch(() => null);
      if (json?.status === "error") {
        // v4 refuses an engine it cannot fly (another model, worn out) - say why.
        setStarted(false);
        setStartError(json.message ?? "The simulator could not start this engine.");
      }
    } catch {
      // backend optional for the local game/gauges to work
    }
  }, [router, ensureSound, savedEngineId, inputOverride, preset]);

  // Pause must ACTUALLY stop the backend's physics loop, not just the frontend's
  // own game/display state - main.py's simulation_loop() runs independently once
  // started, and keeps calling ai.py every simulated second FOREVER until /stop is
  // called, regardless of what the frontend UI shows. Without this, "pausing" only
  // stopped the local game while the backend kept silently hammering the AI service.
  const onTogglePause = useCallback(async () => {
    // Read the session BEFORE the setPaused updater - getSession() is async and
    // the updater function itself must stay synchronous.
    const { data: sessionData } = await supabase.auth.getSession();
    const userId = sessionData.session?.user?.id ?? null;
    setPaused((p) => {
      const next = !p;
      if (next) {
        // final: false - this is a PAUSE, not a genuine stop. The backend keeps
        // the physics session alive (session_active stays true) so the matching
        // /start below resumes rather than resetting the twin's time/altitude/wear.
        fetch(`${API}/stop`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ final: false }),
        }).catch(() => {});
      } else {
        // Backend reuses the existing simulation_id on resume (see main.py's
        // /start) rather than fragmenting one flight into multiple DB rows - the
        // user_id here only matters the first time a fresh one gets created.
        fetch(`${API}/start`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ user_id: userId }),
        }).catch(() => {});
      }
      return next;
    });
  }, []);

  const zeroSensors = useCallback(() => { post("/residuals/zero", {}).catch(() => {}); }, []);

  // Explicit "Stop Simulation" - genuinely ends the flight (not a pause): calls
  // /stop, which main.py already persists to Supabase (closes the simulations row
  // with outcome="stopped" and the last known health/RUL values), then resets the
  // frontend UI back to its pre-start state so the game/gauges show "stopped"
  // rather than leaving a paused-looking UI that implies resuming is still possible.
  const latest = useRef({ aiResult, time: rawTelemetry?.time, sessionEngineHours });
  latest.current = { aiResult, time: rawTelemetry?.time, sessionEngineHours };
  const lastReadings = useCallback(() => {
    const { aiResult: ai, time, sessionEngineHours: hours } = latest.current;
    return {
      healthPercent: ai?.status === "ok" ? ai.health_percent ?? null : null,
      rulPercent: ai?.status === "ok" ? ai.rul_percent_remaining ?? null : null,
      simSeconds: time ?? 0,
      engineHours: hours,
    };
  }, []);
  const onStopClick = useCallback(async () => {
    let stopSucceeded = false;
    let closedId: number | null = null;
    try {
      const res = await fetch(`${API}/stop`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ final: true }),   // explicit, matches the backend default - a genuine Stop
      });
      stopSucceeded = res.ok;
      if (res.ok) {
        const json = await res.json().catch(() => null);
        closedId = json?.simulation_id ?? null;
      }
    } catch {
      // backend optional - local game/gauges still get reset below regardless
    }
    setStoppedSummary({
      simulationId: closedId,
      ...lastReadings(),
      outcome: stopSucceeded ? "Saved" : "Not saved: the simulator could not be reached",
    });
    soundRef.current?.stop();
    setStarted(false);
    setPaused(false);
  }, [lastReadings]);

  // The engine failed and the backend ended the flight itself. Same teardown as Stop,
  // minus the POST: main.py has already stopped its loop and closed the run (outcome
  // "engine_failure"), so calling /stop here would only close a session that no longer
  // exists. flyingRef gates it to one card per flight - the failure frame can arrive
  // more than once if a late broadcast follows it.
  const onEngineFailure = useCallback((simId: number | null, window: string) => {
    if (!flyingRef.current) return;
    flyingRef.current = false;
    setStoppedSummary({
      simulationId: simId,
      ...lastReadings(),
      outcome: `Engine failure: health stayed at 0% for ${window}`,
    });
    soundRef.current?.stop();
    setStarted(false);
    setPaused(false);
  }, [lastReadings]);
  useEffect(() => { onEngineFailureRef.current = onEngineFailure; }, [onEngineFailure]);

  // The post-flight summary is generated by a fire-and-forget task on /stop, so
  // it is never ready the instant this card appears. Poll the row until it lands,
  // then stop. Gives up after ~60s rather than polling forever.
  const [stopGroq, setStopGroq] = useState<{ headline?: string; summary?: string; risk?: string; status?: string } | null>(null);
  useEffect(() => {
    const simId = stoppedSummary?.simulationId;
    if (!simId) { setStopGroq(null); return; }
    let cancelled = false;
    let ticks = 0;
    const tick = async () => {
      ticks += 1;
      const { data } = await supabase
        .from("simulations").select("groq_result").eq("id", simId).single();
      if (cancelled) return;
      if (data?.groq_result) { setStopGroq(data.groq_result); clearInterval(handle); }
      else if (ticks >= 20) clearInterval(handle);
    };
    const handle = setInterval(tick, 3000);
    tick();
    return () => { cancelled = true; clearInterval(handle); };
  }, [stoppedSummary?.simulationId]);

  // Safety net: if the user navigates away entirely (not just pausing) while the
  // simulation is running, the backend loop would otherwise keep running forever
  // with no UI left to show it or pause it. Two mechanisms, for two different
  // ways of "leaving":
  //  - pagehide + sendBeacon: fires on hard refresh, tab close, or typing a new
  //    URL - a regular fetch() is NOT guaranteed to complete once the page
  //    actually starts unloading, but sendBeacon is specifically designed by
  //    browsers to reliably deliver a small POST in exactly this situation.
  //  - the React effect cleanup below: fires on CLIENT-SIDE navigation (clicking
  //    a Navbar link, browser back/forward within this app) - the page never
  //    actually unloads in that case, so pagehide would not fire, but the
  //    component genuinely unmounts and a normal fetch completes fine.
  // Read through a ref: a [started] dependency would run the cleanup whenever Stop
  // flips started to false, sending a second /stop right after the explicit one.
  const startedRef = useRef(started);
  startedRef.current = started;
  useEffect(() => {
    const sendFinalStop = () => {
      if (!startedRef.current) return;
      const body = new Blob([JSON.stringify({ final: true })], { type: "application/json" });
      navigator.sendBeacon(`${API}/stop`, body);
    };
    window.addEventListener("pagehide", sendFinalStop);
    return () => {
      window.removeEventListener("pagehide", sendFinalStop);
      if (startedRef.current) {
        // final: true (explicit) - navigating away entirely is a genuine end of
        // session, not a pause, regardless of whether it happened to be paused
        // at the moment of navigating away.
        fetch(`${API}/stop`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ final: true }),
        }).catch(() => {});
      }
    };
  }, []);

  const flying = started && !paused;
  const liveMargins = (rawTelemetry as { margins?: Record<string, number> } | null)?.margins;
  const heat = useStable({
    cht: round(rawTelemetry?.cht, 1), egt: round(rawTelemetry?.egt, 1), oil_temp: round(rawTelemetry?.oil_temp, 1),
    margins: liveMargins && { cht: round(liveMargins.cht, 2), egt: round(liveMargins.egt, 2), oil_temp: round(liveMargins.oil_temp, 2) },
  });

  return (
    <>
      {/* No site navbar: the cockpit takes the whole screen. From md up the grid is
          exactly one dynamic viewport tall and overflow-hidden prevents page-level
          scroll. On a phone the three columns stack, and one fixed screen height
          squeezed the flight display to a sliver: there the page scrolls and each panel
          keeps a minimum height. The exit link above the sensors is the way out. */}
      <div className="grid grid-cols-1 gap-2 bg-[#050403] p-2 md:h-[100dvh] md:grid-cols-[240px_1fr_240px] xl:grid-cols-[272px_1fr_296px] md:overflow-hidden">
        <div className="flex min-h-0 min-w-0 flex-col gap-2">
          <Link href="/engine" className="flex min-h-[44px] shrink-0 items-center gap-2 rounded-md border border-[#4c3025] bg-[#140f0c] px-3 text-sm font-semibold text-[#d6baa6] transition-colors hover:border-tertiary hover:text-tertiary">
            <ArrowLeft size={16} aria-hidden /> Exit cockpit
          </Link>
          <Sensr
            rawTelemetry={rawTelemetry}
          />
        </div>

        {/* Center column: simulator on top, meters (ring gauge + controls) below.
            min-h-0 on each so flex children actually shrink to fit. */}
        <div className="flex min-h-0 min-w-0 flex-col gap-2">
          {/* Mission strip: which profile is flying, which leg, and who has
              control. Only present on a profile run. */}
          {preset && (
            <div className="shrink-0 flex flex-wrap items-center justify-between gap-2 rounded border border-[#4c3025] bg-[#140f0c] px-2.5 py-1.5">
              <div className="flex items-baseline gap-2 min-w-0">
                <span className="text-[11px] uppercase tracking-[0.12em] text-[#bca18e]">Mission</span>
                <span className="truncate text-[13px] font-bold text-[#efe0d5] md:text-[13px]">{preset.name}</span>
                {activeLeg && (
                  <span className="truncate text-[12px] text-[#aa8f7f]">
                    {missionT0.current === null
                      ? "Starts when the AI comes online"
                      : <>T+{formatSimClock(missionElapsed)} / {formatSimClock(presetDuration(preset))} &middot; Leg {activeLeg.index + 1}/{preset.legs.length} &middot; {activeLeg.leg.label}
                        {" \u00b7 "}{Math.round(activeLeg.leg.altitude)} m
                        {" \u00b7 "}{Math.round(activeLeg.leg.throttle * 100)}%</>}
                  </span>
                )}
                {started && (nextEvent || lastEvent) && (
                  <span className="truncate text-[12px] text-[#ffd27a]">
                    {nextEvent ? <>Next: {nextEvent.label} at T+{formatSimClock(nextEvent.at)}</> : <>Event: {lastEvent}</>}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <span className={`text-[11px] font-bold uppercase tracking-[0.12em] ${autopilotOn ? "text-[#7fc87f]" : "text-[#ff9a72]"}`}>
                  {autopilotOn ? "Autopilot engaged" : "Manual control"}
                </span>
                <button
                  onClick={() => setAutopilotOn((v) => !v)}
                  className="rounded border border-[#4c3025] bg-[#1a110d] px-2.5 py-1 text-[11px] font-bold uppercase tracking-[0.12em] text-[#e8c9a0] transition-colors hover:text-[#ff8050]"
                >
                  {autopilotOn ? "Take control" : "Re-engage"}
                </button>
              </div>
            </div>
          )}
          {!isResume && engineParam && (
            <ScenarioPanel
              api={API}
              engineModel={engineParam}
              started={started}
              applicableFaults={applicableFaults}
              onEngineChoice={setSavedEngineId}
              truth={liveTruth}
              onInputs={setPreInputs}
              initialScenario={preset?.scenario}
            />
          )}
          {startError && (
            <div role="alert" className="flex shrink-0 items-center justify-between gap-3 rounded-md border border-[#84432c] bg-[#21130f] px-3 py-2 text-[13px] text-[#ff9a72]">
              {startError}
              <button type="button" onClick={() => setStartError(null)} className="min-h-8 shrink-0 px-2 font-semibold text-[#f8efdd] hover:text-tertiary">Dismiss</button>
            </div>
          )}
          <div data-testid="flight-display" className="relative h-[400px] pt-9 md:h-auto md:min-h-0 md:flex-[50_1_0%] md:pt-0">
            {/* Bottom-right: the top corners carry the HUD's HDG/ALT and TAS/R-C readouts.
                On a phone the hint text under the display wraps into that corner, so the
                control sits above the display instead, in the box's top padding. */}
            <div className="absolute right-0 top-0 z-20 md:bottom-2 md:right-2 md:top-auto">
              <SoundToggle
                muted={soundMuted}
                volume={soundVolume}
                onToggle={() => { setSoundMuted((m) => !m); if (started && !paused) void ensureSound(); }}
                onVolume={(v) => { setSoundVolume(v); if (soundMuted) setSoundMuted(false); }}
              />
            </div>
            {feedLive && !started && !everStartedRef.current && !resumePending && (
              <div className="absolute inset-0 z-30 flex flex-col items-center justify-center gap-3 bg-[#050403]/95 px-4 text-center">
                <div className="text-[13px] font-bold uppercase tracking-[0.14em] text-[#f8efdd] md:text-[16px]">
                  A flight is already running
                </div>
                <div className="max-w-sm text-[13px] text-[#bca18e]">
                  It was started outside this page (another tab or a script).
                  The panels show it live. Stop it to fly from here.
                </div>
                <button
                  onClick={onStopClick}
                  className="rounded border border-[#7a3030] bg-[#5a2020] px-3 py-1.5 text-[13px] font-bold uppercase tracking-[0.12em] text-[#f8efdd]"
                >
                  Stop that flight
                </button>
              </div>
            )}
            {resumePending ? (
              <div className="flex h-full items-center justify-center rounded border border-outline-variant/30 bg-black/40 text-[13px] uppercase tracking-[0.15em] text-tertiary">
                Restoring flight state...
              </div>
            ) : (
            <Simulator
              // Each engine flies over its own scenery (?engine= from /engine); the 914's by default.
              engine={engineParam}
              autopilot={!!preset && autopilotOn}
              altitudeTarget={activeLeg?.leg.altitude}
              onTelemetryChange={setLiveTelemetry}
              throttle={throttle}
              onThrottleChange={setThrottle}
              airspeedTarget={airspeedTarget}
              onAirspeedTargetChange={setAirspeedTarget}
              started={started}
              paused={paused}
              onStop={onStopClick}
              initialState={resumeInit}
            />
            )}
          </div>
          <div className="min-h-[360px] md:min-h-0 md:flex-[50_1_0%]">
            <Meters
              // While the aircraft is on the CAN bus it owns the set-points (main.py ignores
              // the sliders), so the gauges show its values from telemetry, not local state.
              canLive={canLive}
              speedKnots={Math.round(mpsToKnots(canLive ? Number(rawTelemetry?.airspeed ?? 0) : liveTelemetry?.speed ?? 0))}
              altitude={Math.round(canLive ? Number(rawTelemetry?.altitude ?? 0) : liveTelemetry?.altitude ?? 0)}
              throttle={canLive ? Math.round(Number(rawTelemetry?.throttle ?? 0) * 100) : throttle}
              onThrottleChange={setThrottle}
              targetKnots={Math.round(mpsToKnots(airspeedTarget))}
              onTargetKnotsChange={onTargetKnotsChange}
              started={started}
              onStart={onStart}
              paused={paused}
              onTogglePause={onTogglePause}
              isSignedIn={isSignedIn}
              engineInputs={engineInputs}
              onEngineInputChange={onEngineInputChange}
            />
          </div>
        </div>

        {/* Only pass simSeconds while genuinely running - otherwise this reflects
            whatever the backend telemetry stream happens to contain (which could
            be leftover/unrelated to this frontend session entirely), showing a
            "moving" flight time even while paused or never started. */}
        <Diagnostics
          ai={aiForPanel}
          advisory={advisory}
          residuals={residuals}
          physicsVersion={livePhysicsVersion}
          link={flying ? link : undefined}
          engineHours={started ? round(sessionEngineHours ?? undefined, 1) ?? null : undefined}
          simStatus={simStatus}
          simSeconds={flying ? flightSecond : undefined}
          dataSource={started ? (rawTelemetry as { data_source?: string } | null)?.data_source : undefined}
          onZeroSensors={flying && !isV4Family(livePhysicsVersion) ? zeroSensors : undefined}
          frame={started ? chartFrame.current.frame : null}
          truth={started ? liveTruth : null}
          engine={started ? liveEngine : null}
        />
      </div>

      <section className="grid gap-2 bg-[#050403] p-2 pt-0 md:grid-cols-2">
        <div className="grid content-start gap-2">
          <ForecastPanel active={flying && livePhysicsVersion === "v5"} trigger={shouldForecast(advisory?.severity, aiResult?.fault_detected, liveMargins)} />
          <CopilotPanel />
          <AcousticPanel twinRpm={round(rawTelemetry?.engine_rpm, 0)} cylinders={4} />
        </div>
        <EngineHeatmap engineModel={engineParam} readings={heat} faultsPresent={aiResult?.status === "ok" ? (aiResult as { faults_present?: string[] }).faults_present : undefined} />
      </section>

      <HealthVignette
        active={flying && aiResult?.status === "ok"}
        health={aiResult?.status === "ok" ? aiResult.health_percent : null}
      />

      {/* Shown ONLY after an explicit Stop, never after Pause - this is what makes
          the two feel genuinely distinct instead of both just freezing the game. */}
      {stoppedSummary && (
        <div className="fixed inset-0 z-[100] flex items-center justify-center bg-[#050403]/85 p-4">
          <div role="dialog" aria-modal="true" aria-labelledby="stopped-title"
               className="enter max-h-full w-full max-w-lg overflow-y-auto rounded-xl border border-outline-variant bg-surface p-6">
            <h2 id="stopped-title" className="h3">Flight ended</h2>
            <p className="mt-1 text-sm leading-relaxed text-on-surface-variant">
              {stoppedSummary.outcome}.{" "}
              {/* Engine hours, not wall-clock test time: a 20 second session reads as the
                  hours it put on the engine. */}
              {usesEngineHours(livePhysicsVersion)
                ? <>{stoppedSummary.engineHours != null ? `${stoppedSummary.engineHours.toFixed(1)} engine hours` : "Engine hours unknown"} after {formatSimClock(stoppedSummary.simSeconds)} of flight.</>
                : <>{flightHours(stoppedSummary.simSeconds, "v2").toFixed(1)} h of real-world equivalent flight.</>}
            </p>
            <dl className="mt-5 grid grid-cols-2 gap-6">
              {([["Final health", stoppedSummary.healthPercent], ["Life remaining", stoppedSummary.rulPercent]] as const).map(([label, v]) => (
                <div key={label}>
                  <dt className="text-sm text-on-surface-variant">{label}</dt>
                  <dd className="num text-3xl">{v != null ? `${v.toFixed(0)}%` : "--"}</dd>
                </div>
              ))}
            </dl>
            {/* Post-flight analysis. Only rendered for a run that actually
                persisted - an unsaved local stop has no row to summarize. */}
            {stoppedSummary.simulationId != null && (
              <div className="mt-6 border-t border-outline-variant pt-5 text-sm leading-relaxed text-on-surface-variant" aria-live="polite">
                {!stopGroq && <p>Writing the post-flight analysis. It takes a few seconds.</p>}
                {stopGroq && stopGroq.status !== "ok" && <p>No analysis is available for this flight.</p>}
                {stopGroq && stopGroq.status === "ok" && (
                  <>
                    {/* Plain text only - third-party model output. */}
                    <p className="font-semibold text-primary">{stopGroq.headline}</p>
                    <p className="mt-1.5">{stopGroq.summary}</p>
                    {stopGroq.risk && <p className="mt-1.5">Risk: <span className="text-tertiary">{stopGroq.risk}</span></p>}
                    <Link href={`/mission/report/${stoppedSummary.simulationId}`} className="link mt-3">
                      Full mission report <ArrowRight size={16} aria-hidden />
                    </Link>
                  </>
                )}
              </div>
            )}
            <div className="mt-6 flex flex-col gap-2 sm:flex-row">
              <button type="button" autoFocus onClick={() => setStoppedSummary(null)} className="btn btn-primary flex-1">Fly again</button>
              <Link href="/engine" className="btn btn-ghost flex-1">Back to engines</Link>
            </div>
          </div>
        </div>
      )}
    </>
  );
}

export default function SimulatePage() {
  return (
    <Suspense fallback={null}>
      <SimulatePageInner />
    </Suspense>
  );
}
