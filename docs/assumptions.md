# A1 — Assumptions Register

> **Reading guide.** This document tracks every material assumption behind the MVP in two groups:
> **A** — established physics/engineering principles that the models rely on as *known results*;
> **B** — simplifications made **only for the MVP**, which are modelling choices and are **not** experimentally established for the target machine.
> A future validation phase must test every group-**B** item against real data. Cross-references: `docs/fault_taxonomy.md`, `docs/system_spec.md`.

---

## A. Established physical / engineering principles

These are standard, widely documented laws and results. They are used as the *reasoning basis* for selecting mechanism → sensor couplings, not as measurements of the target machine.

### A.1 Electromagnetic torque ↔ current
For a permanent-magnet synchronous or DC motor operated in the linear (non-saturated) field regime, electromagnetic torque is approximately proportional to armature current:

```
τ_em ≈ k_t · I
```

Consequence used in the MVP: a mechanical load increase surfaces as a measurable current increase. (Idealized; saturation and temperature-dependent constants are out of scope — see group B.)

### A.2 Rigid-body shaft dynamics
```
J · dω/dt = τ_em − τ_load − τ_friction − τ_coupling
```
In quasi-steady operation dω/dt ≈ 0, so motor torque tracks the sum of load and friction. Used by the simulator's torque/current reference computation.

### A.3 First-order thermal balance (Newton's law of cooling)
A body receiving dissipation Q_gen and cooling toward ambient T_amb approaches equilibrium exponentially:
```
C · dT/dt = Q_gen − h·A·(T − T_amb)          T(∞) = T_amb + Q_gen / (h·A)
```
with time constant τ_th = C/(h·A). Drives the overheating fault model and the normal warm-up baseline.

### A.4 Bearing defect-frequency kinematics (rolling-element bearings)
Defect impacts recur at kinematic frequencies determined by geometry and shaft frequency f_r:
```
BPFO ≈ (n/2)·f_r·(1 − (d/D)·cos φ)         outer-race pass frequency
BPFI ≈ (n/2)·f_r·(1 + (d/D)·cos φ)         inner-race pass frequency
BSF  ≈ (D/(2d))·f_r·(1 − ((d/D)·cos φ)²)   ball spin frequency
FTF  ≈ (f_r/2)·(1 − (d/D)·cos φ)           fundamental train frequency
```
n = number of rolling elements; D = pitch diameter; d = element diameter; φ = contact angle. These are accepted diagnostics practice; geometry values are configurable inputs.

### A.5 Vibration-response signatures
- Imbalance / runout → forcing at **1× shaft frequency**.
- Misalignment → forcing at **1× and 2× (plus harmonics)** of shaft frequency.
- Impacts (spalling, loose-part contact) → **short impulsive broadband transients** that excite structural resonance bands (ringing response).
- Relative 1×/2× content differs between angular and parallel misalignment.

### A.6 Damage-progression qualitative pattern
Rolling-contact damage accumulates monotonically through incipient → advanced stages; vibration RMS / broadband energy rises and impulsiveness (kurtosis) rises early. This qualitative pattern is accepted in practice and used for the severity progression of bearing degradation (the severity *quantization* is an MVP choice — group B).

### A.7 Sampling-theorem groundwork
Nyquist–Shannon: a 10 kHz vibration channel supports analysis up to 5 kHz — adequate for shaft harmonics and common bearing defect frequencies at motor speeds typically ≤ ~3000 rpm (frequency-range limits are explicit in B.9).

## B. Simplified assumptions made only for this MVP

> ⚠️ **None of the following is claimed to be experimentally proven for the target machine.** Each item states the simplification, why it is made, and what is at risk.

### B.1 Single operating point per sample
Each sample is generated at one quasi-steady speed and load; no duty-cycle or start/stop transients.
*Impact:* the classifier becomes speed/load-*conditional*; idle-to-run transients are unmodeled.
*Mitigation:* sample across a configurable operating-point grid.

### B.2 Single-fault exclusivity (one label per sample)
Exactly one fault (or healthy) is active per synthetic sample.
*Impact:* a clean 6-class problem; compound faults are invisible to the model.
*Mitigation:* documented scope limit; compound-fault generation is explicitly future work.

### B.3 Fault independence / no cross-coupling
Faults do not interact (bearing heat does not worsen misalignment; a drifty sensor does not mask a real fault in the same sample).
*Impact:* optimistic class separation versus the real world.
*Mitigation:* single-fault samples only; realism checks use single-fault comparisons.

### B.4 Synthesized vibration — no rotordynamics / FEM
Vibration is built from documented components (shaft harmonics + impulsive bursts + low-order resonance bands + colored noise) rather than a full structural/rotordynamic solver.
*Impact:* absolute vibration gains and resonance behavior are approximate; only *relative / mechanism* structure is claimed.
*Mitigation:* features and checks are defined on mechanism frequencies and energies, not absolute levels.

### B.5 Lumped single-node thermal model
One thermal mass with one time constant; no spatial gradients (housing, windings, bearings not separated).
*Impact:* real multi-time-constant thermal dynamics are collapsed into one exponential.
*Mitigation:* acceptable at the sensor-observable level for MVP diagnosis.

### B.6 White additive Gaussian sensor noise
Noise per channel is additive white Gaussian with configurable SNR.
*Impact:* real noise may be colored/correlated/non-Gaussian; classifiers train on optimistic noise.
*Mitigation:* SNR is configurable; the Gaussian choice is a convenience, not a measurement.

### B.7 Sensor drift is a pure measurement artifact
Drift changes only the *measured* value (offset/gain/ramp) of the selected channel; the underlying physical process and all other channels are unchanged.
*Impact:* an unambiguous discriminating signature (real physics unchanged); real closed-loop control could re-conceal drift.
*Mitigation:* control loops are out of MVP scope (open-loop instrumentation assumed).

### B.8 Compressed degradation time
Realistic degradation spans days/weeks; the MVP compresses it so each sample's severity trajectory is parameterized directly.
*Impact:* intra-sample dynamics are steeper than reality; time-to-alarm "calibration landmarks" are invalid.
*Mitigation:* severity is treated as a per-sample label parameter, not a wall-clock prediction.

### B.9 Vibration frequency-range validity
10 kHz sampling ⇒ analysis band ≤ 5 kHz. High-order/high-frequency defect components and sub-synchronous non-stationary defects are out of range.
*Impact:* high-frequency-detection (HFD) features are omitted.
*Mitigation:* documented per operating point; not claimed as full-band fidelity.

### B.10 "Real-like" stand-in test data (if needed)
If no trustworthy real labeled set exists at MVP time, a stand-in evaluation set is generated with a *different seed and perturbed parameters*.
*Impact:* the numbers then measure in-distribution transfer, **not** real-world transfer.
*Mitigation:* every report labels the evaluation set's provenance explicitly (REAL vs STAND-IN).

### B.11 Hand-crafted features first
Features are engineered descriptors (RMS, kurtosis, band energies, defect-band energy ratios, thermal slopes, drift statistics).
*Impact:* feature-engineering effort caps achievable accuracy.
*Mitigation:* the feature module is modular; optional learned features (still CPU-viable) come later.

### B.12 Determinism is version-bound
Fixed seeds guarantee reproducibility only within fixed library versions; bit-level results may change across SciPy/scikit-learn releases.
*Impact:* cross-version runs are best-effort reproducible.
*Mitigation:* record versions (python, numpy, scipy, sklearn) in every report.

### B.13 Statistical stationarity of healthy signals
Within one window and operating point, healthy signals are modeled as stationary (except the intentional temperature warm-up).
*Impact:* un-modeled healthy drift/variability is absent, possibly inflating classifier confidence.
*Mitigation:* healthy variety comes from operating-point sampling; additional healthy variability is a config knob.

---

## C. What this project explicitly does NOT assume
- That synthetic data *replaces* real data (it only augments it).
- That "noise ≈ fault" — the taxonomy rule (see `docs/fault_taxonomy.md` §Intro).
- That any group-**B** mechanism has been validated on real hardware.
- That a stand-in evaluation set equals real-world transfer (B.10).