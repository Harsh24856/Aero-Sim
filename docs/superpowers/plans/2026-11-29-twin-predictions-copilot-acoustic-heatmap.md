# Twin Future Fork, Engine Copilot, Acoustic Diagnosis, 3D Fault Heatmap — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add four cockpit features on top of the live v5 twin: a faster-than-real-time "future fork" forecast with a throttle recommendation, an LLM copilot grounded in live numbers, phone-mic acoustic RPM/misfire diagnosis, and a 3D engine model that glows where the fault is.

**Architecture:** Two new backend modules (`forecast_v5.py`, `copilot.py`) behind two new FastAPI routes in `main.py`, reading the live `twin` and `state` that `main.py` already keeps. Three pure TypeScript libs (`lib/forecast.ts`, `lib/acoustic.ts`, `lib/heatmap.ts`) unit-tested with `node --test`, and four new React panels mounted below `<Diagnostics>` on `/simulate`. No existing page is redesigned; each panel is one inserted line.

**Tech Stack:** Python 3.13 + FastAPI + numpy (backend/.venv), `unittest`; Groq SDK (already used by `summary.py`); Next 16 / React 19 / three 0.185 / @react-three/fiber + drei (already installed); Web Audio API (no library); Node 26 `node --test` for pure TS; Playwright e2e with the mocked backend in `frontend/e2e/fixtures.ts`.

**Spec:** The user's feature brief (this conversation, 2026-11-29), quoted where binding below. No separate spec file. Rulings made without one are provisional.

## Global Constraints

- Physics source: `backend/physics_v5.PistonEngineV5` with `dt=1.0` (coarse equilibrium step, ~0.1 s per 1,200 steps measured). Never step the live `twin` itself; the forecast copies state.
- Forecast horizon default `1200` s (20 min); throttle settings: current throttle plus `[0.85, 0.75, 0.65, 0.55]`, deduplicated, 5 at most (brief: "10–20 minutes ahead … at 4–5 throttle settings").
- Engine life clock in the forecast must use `timescale_v4.engine_hours(start, life_used_h)` (LIFE_SCALE 180), so faults keep growing during the forecast exactly as in `twin_v5.UAVEngineTwinV5.step`.
- Limits come from `eng.margins(out)` (cht, egt, oil_temp, oil_press); a limit is breached when its margin reaches `0.0`. Never hard-code 135/950 in new code.
- Cockpit copy formats (brief): `"At current throttle: CHT redline in 6 min 20 s."`, `"Reduce to 65%: stays under limit, 38 km of range left."`, `"Recommended: 65% power, divert to nearest field."`
- Copilot: Groq via the same env pattern as `summary.py` (`GROQ_API_KEY`, `GROQ_MODEL` default `openai/gpt-oss-120b`). Missing key is a normal state: answer from a deterministic local template. Copilot is advisory prose only; nothing safety-relevant depends on it.
- Copilot answers must cite numbers present in the context it was given (brief: "impressive only if the answers stay grounded in real numbers").
- Acoustic: Web Audio API only, no new npm dependency. Firing frequency `f_fire = rpm/60 × cylinders/2`; all four Rotax specs have `cylinders = 4`.
- 3D heatmap: reuse the existing GLBs in `frontend/public/models/` (paths as in `EngineViewer*.tsx`); no new model assets, no new dependency.
- Do not redesign existing pages or components (user rule). New UI lives in new files; `app/simulate/page.tsx` gets only the mount lines.
- `frontend/AGENTS.md`: this Next.js has breaking changes; read `node_modules/next/dist/docs/` before using any Next API beyond plain client components.
- Backend tests: `cd backend && .venv/bin/python -m unittest tests.<module>`; any test importing `main` sets `AERO_PHYSICS_VERSION=v5` first and runs in its own process (pattern: `tests/test_api_v5.py`). `scripts/test_all.sh` picks up new `tests/test_*.py` automatically.
- Frontend unit tests live in `frontend/unit/*.test.ts`, import libs by relative path with the `.ts` extension, and run with `cd frontend && node --test unit/`. Add `"unit"` to `tsconfig.json` `exclude` and a `"test:unit": "node --test unit/"` script. Libs under test must not use `@/` imports.

## Review Focus

1. Forecast called with no flight running, or with the v3/v4 twin (`twin` lacks `deg`): expect HTTP 409 with a clear message, not a 500.
2. Forecast where no throttle setting stays under limits (severe fault): recommendation must say so (`lowest power, land as soon as possible`), never recommend a breaching setting.
3. `fuel_flow` near 0 (idle / engine failed) in range math: no division by zero; range reported as `null`.
4. Copilot asked before any telemetry exists, or Groq raising/timing out: local template answer with `source: "local"`, HTTP 200.
5. Acoustic input that is silence or noise with no harmonic peak: `estimateRpm` returns `null`, UI shows "no engine tone", never a fake RPM.

---

### Task 1: Future-fork forecast engine + `/forecast` route

**Files:**
- Create: `backend/forecast_v5.py`
- Modify: `backend/main.py` (new `ForecastRequest` model and `POST /forecast` near the `/inject` routes, ~line 1872)
- Test: `backend/tests/test_forecast_v5.py`, `backend/tests/test_forecast_api_v5.py`

**Interfaces:**
- Consumes: `twin_v5.UAVEngineTwinV5` fields `eng`, `deg`, `health`, `start_engine_hours`, `engine_model`, `throttle`, `airspeed`, `_inputs()`; `twin_v4.STATE_FIELDS`; `timescale_v4.engine_hours`.
- Produces: `forecast(twin, throttles: list[float] | None = None, horizon_s: int = 1200, fuel_l: float = 60.0) -> dict` returning
  ```
  {"horizon_s": int, "fuel_l": float, "current_throttle": float,
   "options": [{"throttle": float, "is_current": bool,
                "breach": {"limit": "cht"|"egt"|"oil_temp"|"oil_press", "t_s": int} | None,
                "min_margin": float, "fuel_flow_lph": float, "range_km": float | None,
                "end": {"cht": float, "egt": float, "oil_temp": float, "oil_pressure": float, "engine_rpm": float}}],
   "recommended_throttle": float | None, "divert": bool,
   "lines": [str, ...]}            # cockpit copy, in the brief's formats
  ```
  `POST /forecast` body `{"horizon_s"?: int, "fuel_l"?: float}` returns the same dict.

- [ ] **Step 1: Write the failing tests** in `tests/test_forecast_v5.py`:
  - `test_does_not_touch_live_twin`: snapshot `{f: getattr(tw.eng, f) for f in STATE_FIELDS}`, `tw.deg.faults`, `tw.health`; call `forecast(tw)`; assert all equal afterwards.
  - `test_healthy_engine_no_breach`: fresh 914 twin, seed 1 → every option `breach is None`, `recommended_throttle is not None`, `divert is False`, 5 options, exactly one `is_current`.
  - `test_severe_cooling_fault_breaches_at_high_throttle`: `tw.throttle = 1.0`, `tw.inject_fault("cooling_degradation", 1.0)` (measured 2026-11-29 on 914 seed 1: CHT margin hits 0 at ~136 s at throttle 1.0), assert current option has `breach["limit"] == "cht"` and `0 < t_s <= 1200`, and the recommended throttle is the highest option with `breach is None`.
  - `test_lines_format`: for the breach case, `lines[0]` matches `r"^At current throttle: CHT redline in \d+ min \d+ s\.$"`; a non-breaching option line matches `r"^Reduce to \d+%: stays under limit, \d+ km of range left\.$"`; last line matches `r"^Recommended: \d+% power(, divert to nearest field)?\.$"`.
  - `test_zero_fuel_flow_range_none`: unit-test the helper `_range_km(fuel_l, fuel_flow_lph, speed_ms)` → `None` when `fuel_flow_lph < 0.1`.
  - `test_no_safe_option`: monkeypatch so every option breaches → `recommended_throttle is None`, `divert is True`, last line `"Recommended: lowest power, land as soon as possible."`.
- [ ] **Step 2: Run** `cd backend && .venv/bin/python -m unittest tests.test_forecast_v5 -v` — expect ImportError.
- [ ] **Step 3: Implement `backend/forecast_v5.py`.**
  Per option: new `PistonEngineV5(twin.engine_model, dt=1.0)`, copy `STATE_FIELDS` from `twin.eng`, `copy.deepcopy(twin.deg)`, `life_used_h = twin.eng.life_used_h`; each second build inputs as `dataclasses.replace(twin._inputs(), throttle=t)`, recompute health with `deg.health_at(engine_hours(twin.start_engine_hours, eng.life_used_h))[0]`, step, take `eng.margins(out)`; first channel whose margin hits `0.0` sets `breach` (stop that option early). `min_margin` = min `health_index` seen.
  Range: `_range_km(fuel_l, fuel_flow_lph, speed_ms) = fuel_l / fuel_flow_lph * speed_ms * 3.6`, `None` below 0.1 L/h. Speed per option: `twin.airspeed * sqrt(thrust_option / thrust_current)` clamped to `[0.5, 1.5] × twin.airspeed` — mark with `# ponytail: drag ∝ v² speed estimate, replace when aircraft_sim gives a speed solve`.
  Recommendation: highest throttle with `breach is None`; `divert = current option breaches or twin.severity has any value >= twin_v5.FAULT_PRESENT_SEV`.
  Lines: current breach → `"At current throttle: {LABEL} redline in {m} min {s} s."` (LABEL: `CHT`, `EGT`, `Oil temp`, `Oil pressure`), else `"At current throttle: stays under limit, {km} km of range left."`; one line per non-current option (`"Reduce to {pct}%: …"` when lower, `"Increase to {pct}%: …"` when higher; breaching options say `"{LABEL} redline in …"`); final `"Recommended: {pct}% power[, divert to nearest field]."`. Ruling: there is no airfield database, so the copy stays generic.
- [ ] **Step 4: Run** tests again — expect PASS; also time one `forecast(tw)` call and assert `< 3.0` s in `test_healthy_engine_no_breach`.
- [ ] **Step 5: Write the failing API test** `tests/test_forecast_api_v5.py` (copy the `test_api_v5.py` setup: env var, MockTransport AI, TestClient):
  - `test_forecast_needs_a_flight`: with no flight started, `POST /forecast` → 409.
  - `test_forecast_returns_options`: `POST /start`, wait until `/state` reports running, `POST /forecast {"horizon_s": 120}` → 200, `len(options) in (4, 5)`, `lines` non-empty.
  - `test_bad_horizon`: `{"horizon_s": 0}` and `{"horizon_s": 7200}` → 422 (bounds `1..3600`); `{"fuel_l": -1}` → 422 (`ge=0`).
- [ ] **Step 6: Implement the route** in `main.py`: `ForecastRequest(BaseModel)` with `horizon_s: int = Field(1200, ge=1, le=3600)`, `fuel_l: float = Field(60.0, ge=0, le=500)`; handler raises `HTTPException(409, "no flight running")` when `not state["running"]` and `409, "forecast needs physics v5"` when `not hasattr(twin, "deg")`; runs `forecast_v5.forecast` via `asyncio.to_thread` and returns `safety.json_safe(result)`.
- [ ] **Step 7: Run** both test modules — PASS. Run `scripts/test_all.sh` with `AI_PY=none` — no new failures.
- [ ] **Step 8: Commit** `feat(twin): future-fork forecast with throttle recommendation (/forecast)`.

### Task 2: Forecast cockpit panel

**Files:**
- Create: `frontend/lib/forecast.ts`, `frontend/components/ForecastPanel.tsx`, `frontend/unit/forecast.test.ts`
- Modify: `frontend/app/simulate/page.tsx` (one mount line after `<Diagnostics … />`, ~line 809), `frontend/tsconfig.json` (exclude `unit`), `frontend/package.json` (`test:unit` script)
- Test: `frontend/e2e/forecast.spec.ts`

**Interfaces:**
- Consumes: Task 1's `/forecast` response shape; `API` from `lib/api.ts`; page state `advisory`, `aiResult`, `started`, `paused`.
- Produces: `shouldForecast(advisorySeverity: string | undefined, faultDetected: boolean | undefined): boolean` (true for `caution`/`warning` or `faultDetected`); `formatClock(t_s: number): string` (`380 → "6 min 20 s"`); `<ForecastPanel active={boolean} trigger={boolean} />`.

- [ ] **Step 1: Write failing unit tests** `unit/forecast.test.ts`: `shouldForecast("advisory", false) === false`, `shouldForecast("caution", false) === true`, `shouldForecast(undefined, true) === true`; `formatClock(380) === "6 min 20 s"`, `formatClock(59) === "0 min 59 s"`.
- [ ] **Step 2: Run** `cd frontend && node --test unit/` — FAIL (module missing). Add the tsconfig exclude and the `test:unit` script in this step.
- [ ] **Step 3: Implement** `lib/forecast.ts` and `components/ForecastPanel.tsx`: while `active && trigger`, POST `/forecast` immediately and then every 15 s (one in flight at a time; abort on unmount); render `lines` as a list with the `Recommended:` line emphasised, a "Run forecast" button for a manual run when `active`, a small table of options (throttle, breach, range), and the assumption text `"Assumes {fuel_l} L on board"`. Errors show the response's `detail` text. Match the cockpit's existing palette by reading `components/Diagnostics.tsx`; do not change Diagnostics.
- [ ] **Step 4: Mount** `<ForecastPanel active={started && !paused} trigger={shouldForecast(advisory?.severity, aiResult?.fault_detected)} />` after `<Diagnostics>`.
- [ ] **Step 5: Write e2e** `e2e/forecast.spec.ts` using `fixtures.ts` (extend the route mock for `/forecast` in the test via `page.route`): start state running, send a frame plus `advisory: {severity: "warning"}`; expect the panel to show `"Recommended: 65% power, divert to nearest field."` from the mocked body.
- [ ] **Step 6: Run** `node --test unit/` and `npx playwright test e2e/forecast.spec.ts e2e/cockpit.spec.ts` — PASS; `npx tsc --noEmit` clean.
- [ ] **Step 7: Commit** `feat(cockpit): forecast panel shows time-to-redline and recommended power`.

### Task 3: Engine copilot backend (`/copilot`)

**Files:**
- Create: `backend/copilot.py`
- Modify: `backend/main.py` (feed `copilot.record(out)` once per 1 Hz sample in `simulation_loop` where `state["last_good_telemetry"] = out` is set, ~line 1004; `CopilotRequest` + `POST /copilot`)
- Test: `backend/tests/test_copilot.py`, `backend/tests/test_copilot_api_v5.py`

**Interfaces:**
- Consumes: `state["last_good_telemetry"]`, `state["last_ai_result"]`, `advisory.build_advisory(...)`, `twin.eng.spec` limits (`cht_limit_c`, `egt_limit_c`, `oil_temp_limit_c`, `oil_press_min_bar`), optional last forecast (cache the last `/forecast` result in `state["last_forecast"]` from Task 1's route).
- Produces:
  - `record(sample: dict) -> None` — appends `{t, oil_pressure, oil_temp, cht, egt, engine_rpm, fuel_flow}` to a module `deque(maxlen=3600)`; call only when `sample["sample_new"]` is true.
  - `trend(channel: str, minutes: float) -> dict | None` — `{"now": x, "then": y, "pct_change": p, "minutes": m}` using the oldest sample at least `minutes` old (or the oldest available, reporting the real span); `None` with fewer than 2 samples.
  - `build_context(telemetry: dict | None, ai: dict | None, advisory: dict | None, limits: dict, forecast: dict | None) -> dict` — numbers only, rounded, plus `trends` for oil_pressure, oil_temp, cht, egt over 10 and 40 min.
  - `ask(question: str, context: dict) -> dict` → `{"answer": str, "source": "groq"|"local", "context": dict}`.
  - `POST /copilot` body `{"question": str (1..500 chars)}` → `ask(...)` result. HTTP 200 even with no telemetry.

- [ ] **Step 1: Write failing tests** `tests/test_copilot.py` (no `main` import):
  - `test_trend_pct`: record oil_pressure 2.56 at t=0 … 2.10 at t=2400 s → `trend("oil_pressure", 40)["pct_change"] == -18.0` (±0.1) and `minutes == 40`.
  - `test_context_has_limits_and_ai`: `build_context` with a fake AI result `{"status": "ok", "faults_present": ["oil_pump_degradation"], "fault_modes": {"oil_pump_degradation": {"present": true, "severity": 0.4}}}` keeps the fault name, severity and every limit key.
  - `test_local_answer_cites_numbers`: with the Groq client disabled, `ask("why is oil pressure dropping?", ctx)` → `source == "local"` and the answer contains `"2.1 bar"` and `"18%"` and `"oil_pump_degradation"`.
  - `test_groq_failure_falls_back`: patch the client so `chat.completions.create` raises → `source == "local"`.
  - `test_no_telemetry`: `build_context(None, None, None, limits, None)` then `ask` → answer says no live data yet, `source == "local"`.
  - `test_grounding_check`: with a fake Groq that returns an answer containing a number absent from the context (`"7.7 bar"`), `ask` appends the local template answer and sets `source == "local"`. Ruling: a number-grounding check — every `\d+(\.\d+)?` in the LLM answer must appear (after rounding to the context's precision) in the context's numbers, else fall back. This is the brief's "grounded in real numbers" made testable.
- [ ] **Step 2: Run** `cd backend && .venv/bin/python -m unittest tests.test_copilot -v` — FAIL.
- [ ] **Step 3: Implement `backend/copilot.py`**: Groq client set up the same way as `summary.py` (copy its `_enabled`/`_client` block; do not import `summary`, which imports `db`). System prompt: pilot language, 4 sentences max, cite only numbers from the JSON context, say "not in the data" otherwise, end with one action; `temperature=0.2`, `timeout=8`. Local template: answers from context by keyword (`oil`, `cht|temp|hot`, `fly|today|safe`, fallback = advisory headline + top fault + nearest limit margin).
- [ ] **Step 4: Run** tests — PASS.
- [ ] **Step 5: Write failing API test** `tests/test_copilot_api_v5.py` (setup as `test_api_v5.py`, `GROQ_API_KEY` unset): `POST /copilot {"question": "can I fly today?"}` before a flight → 200, `source == "local"`; `{"question": ""}` → 422; after `/start` and a few seconds, the answer's context has `telemetry.engine_rpm`.
- [ ] **Step 6: Implement** `record` hook and route; route runs `ask` via `asyncio.to_thread`. Store the last forecast in `state["last_forecast"]` inside the Task 1 route.
- [ ] **Step 7: Run** both modules and `AI_PY=none scripts/test_all.sh` — PASS.
- [ ] **Step 8: Commit** `feat(copilot): grounded "ask the engine" endpoint with local fallback`.

### Task 4: Copilot chat panel

**Files:**
- Create: `frontend/components/CopilotPanel.tsx`
- Modify: `frontend/app/simulate/page.tsx` (one mount line after `<ForecastPanel>`)
- Test: `frontend/e2e/copilot.spec.ts`

**Interfaces:**
- Consumes: `POST /copilot` from Task 3.
- Produces: `<CopilotPanel />` (no props; works before a flight).

- [ ] **Step 1: Write e2e** `e2e/copilot.spec.ts`: mock `/copilot` to return `{"answer": "Oil pressure 2.1 bar, down 18% over 40 min.", "source": "groq", "context": {}}`; type into the textbox labelled `Ask the engine`, press Enter; expect the answer text and a `grounded in live data` badge; a second mocked 500 shows `Copilot unavailable` and keeps the earlier answer.
- [ ] **Step 2: Run** `npx playwright test e2e/copilot.spec.ts` — FAIL.
- [ ] **Step 3: Implement** the panel: labelled input (`aria-label="Ask the engine"`), two suggestion chips (`Why is oil pressure dropping?`, `Can I fly today?`), message list, disabled submit while waiting, `source` badge (`groq` → "grounded in live data", `local` → "offline answer"). Keep the last 10 messages in component state only.
- [ ] **Step 4: Mount** and run the spec plus `e2e/cockpit.spec.ts` — PASS; `npx tsc --noEmit` clean.
- [ ] **Step 5: Commit** `feat(cockpit): copilot chat panel`.

### Task 5: Acoustic DSP library

**Files:**
- Create: `frontend/lib/acoustic.ts`, `frontend/unit/acoustic.test.ts`

**Interfaces:**
- Produces:
  - `firingHz(rpm: number, cylinders: number): number` = `rpm / 60 * cylinders / 2`.
  - `estimateRpm(mag: Float32Array, sampleRate: number, fftSize: number, cylinders: number, rpmMin = 1200, rpmMax = 6200): {rpm: number, confidence: number} | null` — harmonic sum over the first 4 harmonics of `f_fire` for each candidate RPM in 10 rpm steps; `null` when the best score is under `3×` the median bin magnitude (no engine tone). `mag` is linear magnitude (convert from `AnalyserNode.getFloatFrequencyData` dB in the caller).
  - `misfireScore(mag: Float32Array, sampleRate: number, fftSize: number, rpm: number, cylinders: number): number` in `[0, 1]` — energy at cycle-frequency multiples `k·rpm/120` that are not multiples of `f_fire`, divided by total energy at all `k·rpm/120` for `k = 1..2·cylinders`.
  - `MISFIRE_THRESHOLD = 0.35` — calibration knob; tune against real run-up audio.
  - `fft(re: Float32Array): Float32Array` radix-2 magnitude helper, used only by tests and file analysis (the live path uses `AnalyserNode`).

- [ ] **Step 1: Write failing tests** `unit/acoustic.test.ts`, synthesising 1 s at 48 kHz:
  - `firingHz(5000, 4) === 166.666…`.
  - Pulse train at `f_fire` for 4200 rpm (4 cyl) + white noise SNR 10 dB → `estimateRpm` within ±60 rpm, `confidence > 0`.
  - Same train with every 4th pulse removed (one dead cylinder) → `misfireScore > MISFIRE_THRESHOLD`; clean train → `< MISFIRE_THRESHOLD`.
  - White noise only → `estimateRpm === null`.
  - Silence (all zeros) → `null`, no NaN thrown.
- [ ] **Step 2: Run** `node --test unit/` — FAIL.
- [ ] **Step 3: Implement** `lib/acoustic.ts` (no `@/` imports, no DOM).
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(acoustic): RPM and misfire estimation from an audio spectrum`.

### Task 6: Acoustic panel (mic + audio file)

**Files:**
- Create: `frontend/components/AcousticPanel.tsx`
- Modify: `frontend/app/simulate/page.tsx` (one mount line after `<CopilotPanel />`)
- Test: `frontend/e2e/acoustic.spec.ts`

**Interfaces:**
- Consumes: Task 5 functions; live `rawTelemetry?.engine_rpm` from the page as the twin's expected RPM.
- Produces: `<AcousticPanel twinRpm={number | undefined} cylinders={4} />`.

- [ ] **Step 1: Write e2e** `e2e/acoustic.spec.ts`: panel renders `Listen (mic)` and `Analyse audio file` controls; before input shows `no engine tone`; with `twinRpm` from a sent frame (`engine_rpm: 4321`) shows `Twin expects 4321 rpm`. (Mic and decoding are not exercised headless.)
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement**: mic via `navigator.mediaDevices.getUserMedia({audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false}})` → `AudioContext` → `AnalyserNode` (`fftSize 16384`), analyse every 250 ms; file input (`accept="audio/*,video/*"`) decoded with `decodeAudioData` and analysed in 1 s windows (play it through the same analyser so a judge hears it). Show estimated RPM, confidence, delta vs `twinRpm` (`Δ +120 rpm`), and `Cylinder misfire suspected` when `misfireScore > MISFIRE_THRESHOLD` for 3 consecutive windows. Stop tracks and close the context on unmount. Permission denied → `Microphone blocked — use an audio file`. Note in the panel: the propeller (gear ratio 2.4286) adds its own tone.
- [ ] **Step 4: Mount** with `twinRpm={rawTelemetry?.engine_rpm}`; run spec + `cockpit.spec.ts` — PASS; `npx tsc --noEmit` clean.
- [ ] **Step 5: Manual check** (record in report): play a public Rotax run-up clip through the file input; note the estimated RPM vs the clip's stated RPM, and adjust `MISFIRE_THRESHOLD` only with that evidence.
- [ ] **Step 6: Commit** `feat(cockpit): acoustic RPM and misfire panel`.

### Task 7: Heatmap mapping library

**Files:**
- Create: `frontend/lib/heatmap.ts`, `frontend/unit/heatmap.test.ts`

**Interfaces:**
- Produces:
  - `type PartGroup = "cylinder" | "exhaust" | "oil" | "ignition" | "intake" | "fuel" | "boost" | "cooling" | "prop" | "other"`.
  - `partGroup(nodeName: string): PartGroup` — prefix rules from the GLB node names: `cylinder_*`, `head_*` → cylinder; `exhaust*`, `header_*` → exhaust; `oil_*`, `turbo_oil_*` → oil; `spark_plug*`, `plug_*`, `ignition*`, `coil_pack` → ignition; `air_filter*`, `filter_*` → intake; `carb*`, `fuel_*`, `injector_*` → fuel; `turbo*` (not `turbo_oil_*`), `intercooler*` → boost; `coolant_*`, `cooling_fan` → cooling; `prop_*` → prop.
  - `FAULT_GROUP: Record<string, PartGroup>` for all 14 fault modes: air_filter_fouling→intake, compression_loss→cylinder, valve_leakage→cylinder, turbo_degradation→boost, wastegate_fault→boost, intercooler_fouling→boost, injector_fouling→fuel, ignition_degradation→ignition, combustion_instability→cylinder, bearing_wear→oil, oil_pump_degradation→oil, oil_degradation→oil, cooling_degradation→cooling, prop_erosion→prop.
  - `heatColor(value: number, nominal: number, limit: number): [number, number, number]` — RGB 0..1, blue at/below nominal, through yellow, red at/above limit.
  - `faultGroups(faultsPresent: string[] | undefined): Set<PartGroup>`.

- [ ] **Step 1: Write failing tests**: `partGroup("cylinder_L2") === "cylinder"`, `partGroup("turbo_oil_return") === "oil"`, `partGroup("turbocharger") === "boost"`, `partGroup("case_bolt") === "other"`; every key of `FAULT_GROUP` equals the 14 names above; `heatColor(105, 105, 135)` is blue, `heatColor(135, 105, 135)` is red, `heatColor(200, 105, 135)` clamps to red; `faultGroups(["oil_pump_degradation", "bogus"])` → `{"oil"}`.
- [ ] **Step 2: Run** — FAIL. **Step 3: Implement.** **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(heatmap): map GLB parts and fault modes to engine subsystems`.

### Task 8: 3D fault heatmap panel

**Files:**
- Create: `frontend/components/EngineHeatmap.tsx`
- Modify: `frontend/app/simulate/page.tsx` (one mount line after `<AcousticPanel />`)
- Test: `frontend/e2e/heatmap.spec.ts`

**Interfaces:**
- Consumes: Task 7; GLB paths: 912 `/models/rotax-style-912-boxer-uav-engine.glb`, 914 `/models/uav-engine-914.glb`, 915 `/models/rotax-style-915-turbo-uav-engine.glb`, 916 `/models/rotax-916-engine.glb`; live `cht`, `egt`, `oil_temp` and `aiResult.faults_present`; nominal/limit values sent from the backend (add `limits` to `client_frame` only if the frame lacks them — check `margins` already in the frame first and prefer deriving from it).
- Produces: `<EngineHeatmap engineModel={string} telemetry={RawTelemetry | null} faultsPresent={string[] | undefined} />`.

- [ ] **Step 1: Write e2e** `e2e/heatmap.spec.ts`: panel shows a `<canvas>`; after a frame with `ai: {status: "ok", faults_present: ["oil_pump_degradation"]}` the legend lists `Oil system — fault`; legend shows the live `CHT` value from the frame.
- [ ] **Step 2: Run** — FAIL.
- [ ] **Step 3: Implement**: load with `useGLTF`, clone scene and clone every material before editing (same reason as `EngineViewer912.tsx`); classify each mesh by the nearest named ancestor via `partGroup`; colour cylinder meshes by CHT, exhaust by EGT, oil by oil temp (lerp into the material's existing colour, 60% heat); fault groups pulse emissive red (`useFrame`, 1.2 Hz) — respect `prefers-reduced-motion` with a steady glow. Ruling: physics_v5 has one lumped CHT/EGT, not per cylinder, so all cylinders share one heat colour; the legend says "lumped CHT". Lazy-load the canvas (`next/dynamic`, `ssr: false`) so the cockpit's first paint does not wait on the GLB. A text legend lists every highlighted group for screen readers.
- [ ] **Step 4: Mount** with `engineModel={engineParam}`; run spec + `cockpit.spec.ts` (desktop and mobile projects) — PASS; `npx tsc --noEmit` clean.
- [ ] **Step 5: Commit** `feat(cockpit): 3D engine heatmap with fault glow`.
