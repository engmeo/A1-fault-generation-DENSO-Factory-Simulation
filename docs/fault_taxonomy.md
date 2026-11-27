# A1 — Fault Taxonomy (mechanism contracts)

> **Critical rule.** Faults must **never** be modeled as arbitrary random noise. Every synthetic fault must carry an explicit physical/mechanical mechanism, and the taxonomy must explain *why* each affected sensor changes. The Phase-2 `faults/` implementation is bound to this document. (Underlying physics items live in `docs/assumptions.md` §A.)

## 0. Conventions

- **Severity `s` ∈ [0, 1]:** 0 = healthy, 1 = extreme for that fault class. Interior bands are *calibration points, not experimentally proven stage boundaries*:
  `0.00–0.25` marginal · `0.25–0.50` slight · `0.50–0.75` moderate · `0.75–1.00` severe.
- **Onset behavior:** *instantaneous* (active from t = 0) or *gradual / incipient* (ramps within the sample via a configurable schedule).
- **Affected variables** = physical quantities; **affected sensors** = measurement channels. A fault may change physical variables that have no dedicated sensor (then only secondary channels reveal it).
- **Exclusivity:** one fault per sample (assumption B.2). **Healthy** = no active fault at the configured operating point.

## 1. Class summary

| ID | Fault | Primary sensor(s) | Secondary sensor(s) | Temporal character |
|---|---|---|---|---|
| F1 | Bearing degradation | vibration | current, torque, temperature | progressive, monotone |
| F2 | Shaft misalignment | vibration | current, torque, temperature (mild) | persistent, quasi-stationary |
| F3 | Overheating / cooling degradation | temperature | current (weak) | slow first-order transient |
| F4 | Sensor drift | the targeted channel | — (pure artifact) | slow monotone ramp / offset |
| F5 | Intermittent mechanical fault | vibration | current, torque (spikes) | stochastic bursts, on/off |

---

## F1. Bearing degradation

### Physical / mechanical mechanism
Rolling-contact fatigue produces **flaking / spalling** on a raceway or element. Each time a rolling element crosses the defect it is struck → an **impact** excites bearing/structure resonance → **short broadband vibration bursts** recurring at the kinematic defect frequency (BPFO/BPFI/BSF; assumption A.4). The damaged raceway also raises **rolling friction** → the motor delivers more **torque and therefore more current** (A.1), and the extra dissipation slowly heats the bearing/housing → **temperature rises**.

### Affected variables / sensors
- **Vibration (radial):** primary — impulsive bursts, elevated broadband energy, RMS ↑, early-to-mid-stage kurtosis ↑.
- **Torque & current:** secondary — mean ↑ and slight ripple ↑ (friction coupling), small.
- **Temperature:** secondary — slow ↑ (coupling gain).
- **Speed:** assumed controlled, so ≈ unchanged (not an F1 signature in the MVP).

### Expected temporal behavior
- Within a sample (parameterized severity trajectory): RMS ↑ monotone in severity; **kurtosis peaks in the early/mid stage** (impulsiveness dominates) then flattens as the broadband rise takes over at high severity.
- Across samples: severity `s` is the independent variable; impact amplitude/rate and broadband floor scale with `s`. No stochastic failure-time modeling.

### Severity parameter
- `s_bearing ∈ [0,1]` mapped to: impulse amplitude multiplier, impact rate (multiple of the defect frequency), broadband noise-floor rise, friction/heat coupling gains.
- **Defect site selectable:** outer race (BPFO), inner race (BPFI), ball (BSF) — changes the recurring frequency; the inner-race defect additionally shows amplitude modulation at f_r (load-zone effect, approximate).

### Onset behavior
- Realistic default: *incipient / gradual*. MVP supports *gradual* (`s(τ)` ramps 0→target over a configurable duration, then holds) or *instantaneous*.

### Controllable parameters
```
geometry    n, D, d, contact_angle · defect_site (outer | inner | ball)
operating   shaft frequency f_r, load torque (from operating point)
severity    s_bearing target · ramp schedule for gradual onset
coupling    friction_gain (Δτ per s) · heat_gain (ΔT per s)
noise/rng   vibration SNR · RNG seed
```

### Limitations of the simplified model
- Impulses are synthesized as decaying-ringing bursts at one configurable resonance band — **not** a structural vibrational model (B.4).
- One defect site per sample; no multi-site spalling.
- Inner-race load-zone amplitude modulation is an approximation (standard in diagnostics, still approximate).
- Degradation-time physics compressed (B.8); no fatigue/lifetime mechanics.

## F2. Shaft misalignment

### Physical / mechanical mechanism
Angular and/or parallel misalignment at the motor↔load coupling means the force path is no longer coaxial: the coupling transmits **reaction forces and bending moments that rotate with the shaft** (A.5). This produces strong **periodic forcing at 1× and 2× (plus higher harmonics) of shaft frequency** in the radial/axial vibration. Because torque must also be transferred through the misaligned geometry, the motor load rises slightly → **mean torque/current ↑**; coupling flexing adds slight heating → **mild temperature ↑**.

### Affected variables / sensors
- **Vibration (radial):** primary — elevated 1×, 2×, ··· harmonics; the 2×/1× ratio reacts to the angular vs parallel mix.
- **Current & torque:** secondary — mean ↑ and ripple ↑ (weak coupling).
- **Temperature:** secondary, mild, slow.
- **Speed:** ≈ unchanged (controlled).

### Expected temporal behavior
- Persistent and quasi-stationary within a sample (statistical time-invariance up to noise).
- Amplitude scales with the alignment error and with shaft speed (default ∝ ω², configurable exponent) — an approximation (group B).
- **No self-progression** within a sample; "progression" means running the same fault at higher `e`/`α` values.

### Severity parameter
- Physical knobs: parallel offset `e` [µm/mm] and angular error `α` [mrad]; aggregate `s_misalign ∈ [0,1]` scales both, or the two knobs are set independently.
- Mapping to gains on the 1× and 2× harmonic amplitudes and the higher-harmonic rolloff.

### Onset behavior
- Realistic: *abrupt* (arises at an assembly/maintenance event) → MVP default *instantaneous* (active from sample start).
- Optional *gradual* ramp of `e`/`α` for "coupling-loosening" scenarios (config flag).

### Controllable parameters
```
severity    e (offset) · α (angle) · or aggregate s_misalign · speed exponent (default 2)
harmonics   harmonic count · rolloff · 2×/1× ratio knob (angular vs parallel emphasis)
coupling    friction/load penalty gain (Δτ per severity) · heat gain (ΔT per severity)
operating   shaft frequency · load torque
onset       instantaneous | gradual ramp
noise/rng   vibration SNR · RNG seed
```

### Limitations of the simplified model
- Forcing is injected as harmonic shaking at the coupling point — **not** derived from multipart rotordynamics (B.4).
- No full coupling model (elasticity, angular-contact load distribution).
- Structural amplification reduced to a few lumped resonance bands; cross-channel phase relationships are heuristic.
- ω² scaling is an approximation, not a fitted curve.

---

## F3. Overheating / cooling degradation

### Physical / mechanical mechanism
Cooling capability degrades (blocked vents, worn fan, reduced coolant flow, fouled heat exchanger) while heat generation stays ≈ constant. The thermal balance (A.3) shifts:

```
C · dT/dt = Q_gen − η_cool · h·A · (T − T_amb)      η_cool ∈ (0,1]
T(∞) = T_amb + Q_gen / (η_cool · h·A)
```

Equilibrium temperature rises as cooling efficiency falls; the transient is a **first-order exponential** with the machine's thermal time constant. Secondary: hotter windings → slightly higher resistance → small efficiency loss → **weak current increase** (configurable).

### Affected variables / sensors
- **Temperature:** primary — exponential rise to a higher plateau; the plateau is monotone in severity.
- **Current:** secondary, weak (a few % at high severity, configurable).
- **Torque:** ≈ unchanged. **Speed:** ≈ unchanged.

### Expected temporal behavior
- Slow transient: exponential approach, no oscillation, no overshoot; after the ramp the temperature holds at the new equilibrium.
- Response time = τ_th = C/(h·A) (thermal time constant), intentionally *slow* compared with other channels (1 Hz sampling is appropriate).

### Severity parameter
- `s_heat ∈ [0,1]` → cooling-efficiency factor `η_cool` in a configurable range (e.g., 0.6–1.0) and/or thermal-resistance multiplier `R_th = 1/(h·A)`.
- Optional second knob: `Q_gen` multiplier (e.g., partial clog raising internal friction → extra dissipation).

### Onset behavior
- Realistic: *gradual* cooling degradation. The MVP injects a **step in η_cool at a configurable onset time** and lets the first-order thermal model respond — the physics shapes the transient, not a hand-drawn curve.
- *Instantaneous* option: fault active from t = 0 (same first-order response from the initial thermal equilibrium).

### Controllable parameters
```
thermal     thermal capacitance C · nominal h·A · ambient T_amb · Q_gen
severity    η_cool factor · optional R_th multiplier · optional Q_gen multiplier
onset       onset time within sample | instantaneous
coupling    winding-efficiency penalty (ΔI per severity)
noise/rng   temperature channel noise std · RNG seed
```

### Limitations of the simplified model
- **Single lumped node** (B.5): no spatial gradients, no cooling-air/fluid dynamics, no multi-compartment (winding/bearing/housing) time constants.
- No insulation-lifetime / IEC aging model — the metric is the temperature trajectory only.
- The ΔI coupling is heuristic and not experimentally calibrated (group-B status).
- First-order assumption only; ambient is assumed constant during a sample.

## F4. Sensor drift

### Physical / mechanical mechanism
A **measurement-chain** fault, not a machine fault: aging, thermal stress on the sensing element/electronics, contamination, or connector degradation introduce a *measurement error* while the true physical quantity is unaffected. Configurable drift families:

```
offset:        x_meas = x_true + b(τ)                    (constant or slowly varying bias)
gain:          x_meas = g(τ)·x_true
linear ramp:   b(τ) = b0 + rate·τ
saturating:    b(τ) = b_max·(1 − exp(−τ/τ_drift))
stuck (opt.):  x_meas ≈ const                            (reduced sensitivity)
```

The **discriminating property** vs F1–F3/F5: only the *measured value* of one channel changes; the simulated physics is unchanged.

### Affected variables / sensors
- **Physical variables:** none (truth signal unmodified).
- **Targeted sensor:** the channel configured to drift (default options: temperature, current; torque/speed supported).
- All other channels show their healthy signals.

### Expected temporal behavior
- Slow, monotonically evolving measurement error within the sample (ramp or saturating exponential), or a step offset at an event time.
- The error's shape is a configurable function; the measured signal = truth + drift + sensor noise.

### Severity parameter
- `s_drift ∈ [0,1]` → amplitude relative to sensor **full scale (FS)**: e.g., `offset = s_drift·k_FS·FS`, `rate = s_drift·k_rate·FS/hour`, or `gain ∈ [1−k, 1+k]`.
- `k_FS`, `k_rate`, `k_gain` are configurable so severity semantics remain explicit.

### Onset behavior
- *Gradual* by nature (linear ramp or saturating exponential) is the default; *instantaneous offset* is available as an option (start time within the sample).

### Controllable parameters
```
channel     temperature | current | torque | speed
family      offset | gain | linear ramp | saturating | (optional) stuck
severity    s_drift · k_FS · k_rate · gain bounds
timing      onset time within sample · sign (+/−) · τ_drift
noise/rng   independent noise seed (separable from process noise)
```

### Limitations of the simplified model
- Pure artifact: no feedback path into process control (B.7); no calibration/redundancy logic.
- Single-channel drift per sample (B.2).
- Drift-shape families are convenient models, **not** fitted to a specific transducer type (group-B status).

## F5. Intermittent mechanical fault

### Physical / mechanical mechanism
A loose part (un-tightened bracket/bolt, coupling element, or a foreign object) makes **occasional mechanical contact** with a rotating or vibrating structure. Each contact generates a short, high-energy **impact** → transient **vibration burst**; the contact also momentarily raises friction/load → short **torque and current spikes** (smoothed by motor inertia). Between events the machine behaves nominally — this intermittency is the fault's diagnostic signature.

### Affected variables / sensors
- **Vibration (radial):** primary — band-limited transient bursts on top of the nominal spectrum.
- **Current & torque:** secondary — coincident short spikes (amplitude low-passed by motor inertia; coupling gain configurable).
- **Temperature:** ≈ unchanged. **Speed:** ≈ unchanged.

### Expected temporal behavior
- Stochastic **on/off process**: event times modeled as a **Poisson point process** with rate `λ` [events/hour] — a modelling choice, not a measurement (group B).
- Event durations drawn from a configurable family (e.g., log-normal/uniform, ~10–200 ms).
- Bursts: amplitude multiplier vs nominal; decaying-ringing envelope at a resonance band.
- Feature impact: windowed burst statistics (crest factor, kurtosis) discriminate F5 even at low duty cycle.

### Severity parameter
- `s_inter ∈ [0,1]` scales: burst amplitude multiplier, expected event rate `λ` (interpolated between configurable λ_min/λ_max), and burst-duration scale.
- **Duty cycle** (≈ λ × mean duration) is a derived quantity reported in realism checks.

### Onset behavior
- Sudden and unpredictable by nature; no onset ramp. The MVP schedules the stochastic process from sample start; per-seed event sets are reproducible.

### Controllable parameters
```
mechanism   burst amplitude multiplier · resonance band · impulse decay
temporal    λ(s) bounds · duration distribution family + parameters
coupling    current/torque spike gain · inertial smoothing (low-pass)
randomness  RNG seed for event timestamps (reproducible)
noise/rng   vibration & current SNR · seed
```

### Limitations of the simplified model
- No multi-body loose-part mechanics (impact events are **injected**, not simulated) (B.4).
- Poisson / memoryless inter-arrival times assumed; real processes can be clustered or order-locked to shaft rotation.
- No "loosening progression" coupling (event rate constant per sample); no interaction with other faults.

---

## 2. Mechanism → sensor manifestation matrix (summary)

| Fault | speed | torque | current | temperature | vibration |
|---|---|---|---|---|---|
| F1 Bearing degradation | ≈ | ↑ (sec.) | ↑ (sec.) | ↑ (sec., slow) | **primary**: impulses @ BPFO/BPFI/BSF |
| F2 Shaft misalignment | ≈ | ↑ (sec.) | ↑ (sec.) | ↑ (mild) | **primary**: 1×/2× harmonic rise |
| F3 Overheating | ≈ | ≈ | ↑ (weak) | **primary**: exponential rise | ≈ |
| F4 Sensor drift | (targeted channel only) | (targeted channel only) | (targeted channel only) | (targeted channel only) | (targeted channel only) |
| F5 Intermittent | ≈ | spikes (sec.) | spikes (sec.) | ≈ | **primary**: burst transients |

`≈` negligible; `↑` moderate increase; exact severity-dependent strengths are configurable per fault.

Each row is a **mechanism contract**: the Phase-2 `faults/` modules must reproduce these manifestations through the stated mechanisms and must **not** introduce unexplained channel changes. A future fault addition follows the same structure — explicit mechanism, affected variables/sensors, temporal behavior, severity, onset, controllable parameters, and stated limitations.