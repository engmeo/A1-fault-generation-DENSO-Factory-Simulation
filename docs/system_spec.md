# A1 — Industrial Fault-Data Generation & Diagnosis: System Specification

- **Status:** Phase 0 — specification only. No simulator or ML code is implemented yet.
- **Constraint envelope:** Python, NumPy, Pandas, SciPy (as needed), scikit-learn, matplotlib; CPU-only; no GPU / Unity / Unreal / Isaac Sim / Docker / large external datasets.

---

## 1. Problem Statement

### 1.1 Background
Industrial fault (machine-health) datasets are scarce for three structural reasons: real faults are rare events, run-to-failure campaigns are expensive, and fault labels are costly to obtain. A diagnostic classifier trained on healthy data alone is blind to faults; a classifier starved of fault examples generalizes poorly to the rare fault classes.

The A1 project addresses this with **mechanism-based synthetic data**: a nominal model of a *healthy* machine is perturbed by explicit, physically motivated fault mechanisms. The resulting synthetic sensor recordings carry *explained* changes, not arbitrary ones, so the generated data is a plausible stand-in for real fault recordings (see `docs/fault_taxonomy.md`).

### 1.2 MVP Goal
Deliver an end-to-end, CPU-only pipeline:

```
normal machine simulation
→ mechanism-based fault injection
→ synthetic fault dataset
→ balanced dataset
→ fault classifier
→ evaluation before/after synthetic augmentation
```

and answer the core experiment question quantitatively:

> **Does adding mechanism-based synthetic fault samples to a small real labeled training set improve held-out fault-diagnosis performance, and by how much?**

### 1.3 Initial sensors
| Channel | Physical quantity | MVP sampling rate (planned) |
|---|---|---|
| `speed` | rotational speed (rpm / Hz) | 100 Hz |
| `torque` | motor torque (N·m) | 100 Hz |
| `current` | motor current (A) | 100 Hz |
| `temperature` | housing temperature (°C) | 1 Hz |
| `vibration` | radial acceleration (m/s²) | 10 kHz |

### 1.4 Target machine (simulated)
A motor-driven **industrial assembly machine / production cell**: electric motor → coupling → bearing-supported shaft → assembly tool/load, instrumented as in §1.3. The MVP simulates a *single machine instance* over a small grid of operating points.

### 1.5 Initial fault classes
`healthy`, `bearing_degradation`, `shaft_misalignment`, `overheating`, `sensor_drift`, `intermittent_fault` — per-class mechanism contracts in `docs/fault_taxonomy.md`.

### 1.6 Scope
- **In scope (later phases):** simulator, mechanism-based fault injection, dataset generation & balancing, feature extraction, classifier, experiment harness, evaluation.
- **Out of scope:** hardware test rig, real-time operation, deployment, GPU/deep-learning pipelines, physics-engine-grade fidelity, multi-fault co-occurrence, large external datasets.

## 2. System Inputs
Everything is supplied by one YAML experiment deck (`configs/mvp.yaml`) plus code defaults.

**Machine / operating point**
- Commanded and rated speed, base load torque, rotor inertia, friction coefficients, motor torque constant
- Ambient temperature

**Sensor model (per channel)**
- Sampling rate, units, additive Gaussian-noise level (SNR dB), optional quantization/saturation flags

**Fault injection (per class)**
- Fault class and target channel(s); severity (normalized 0–1 and/or physical value per `docs/fault_taxonomy.md`)
- Onset behavior (instantaneous vs gradual, onset time, ramp schedule)
- Fault-specific controllable parameters (values/ranges per channel)

**Dataset & experiment**
- Samples per class; seconds per sample; operating-point list
- Size of the small *real* labeled training subset (the baseline data)
- Balancing method + target counts; split fractions; global RNG seed

## 3. System Outputs
1. Raw synthetic dataset files under `data/` (per-class CSVs or a combined labeled frame; Parquet optional).
2. Balanced **train / validation / test** split index files (+ cached feature matrices).
3. Trained classifier artifacts (joblib) under `results/` — baseline and augmented.
4. Evaluation artifacts under `results/`: metrics table (JSON/CSV), confusion-matrix PNGs, per-class report, augmentation-gain chart, sample-signal previews.
5. `results/report.md` — narrative interpretation of everything above.

## 4. System Workflow
```
config (YAML deck)
  ↓
simulator/                   generate nominal healthy sensor recordings per operating point
  ↓
faults/injector.py           apply exactly one fault mechanism per sample (label + params)
  ↓
dataset/generation.py        assemble labeled synthetic samples → data/
  ↓
dataset/balance.py + splits.py   balance classes; deterministic splits (train/val/test)
  ↓
models/features.py           feature vectors (time- & frequency-domain) per sample
  ↓
models/classifier.py         fit (a) baseline on real train only, (b) augmented on real+synthetic
  ↓
evaluation/                  metrics + plots on the locked real test set → results/report.md
```

**Boundary rules**
- Synthetic generation (top half) never reads the real test set.
- The injector is the *only* place where a sample can be labeled faulty → the structure enforces "no noise as fault".
- Splits are deterministic given the seed and are cached on first creation.

## 5. Success Metrics

### 5.1 Classifier quality (on the locked real test set)
- Balanced accuracy (macro-recall) — headline metric
- Macro-F1 — robustness check
- Per-class precision/recall — reveals classes the synthetic data transfers badly
- Confusion matrices — exposes class confusions (e.g., misalignment ↔ bearing)

### 5.2 Augmentation gain (the MVP's core question)
- Δ metric = metric(augmented) − metric(baseline), reported per metric
- Saturation curve: Δ vs synthetic samples per class (sweep, e.g., 100 / 500 / 1000 / 5000)
- Synthetic-only classifier performance as a sanity diagnostic of intrinsic synthetic quality

### 5.3 Dataset-realism self-checks (no real data required)
- Physical-plausibility ranges: temperature equilibrium ≥ ambient, current within motor rating, speed within control band
- Mechanism-presence checks: bearing fault-frequency band energy grows with severity; misalignment 2×-harmonic amplitude grows with offset; thermal equilibrium rises as cooling efficiency falls; drift shapes match their configured families
- Stationarity of healthy samples within a window, with the measurement reported

### 5.4 Engineering quality
- Run time: end-to-end experiment ≤ ~10 min on a laptop-class CPU (soft budget; revised in Phase 1)
- Determinism: identical seed ⇒ identical splits, dataset, and metrics (fixed library versions)

## 6. Baseline vs Synthetic-Augmentation Experiment

### 6.1 Evaluation data ("real" set)
A small labeled set of the target machine (healthy + 5 fault classes). If a trustworthy real dataset is unavailable at MVP time, a stand-in "real-like" set is generated with a different seed and perturbed parameters and **explicitly labeled as a stand-in** in the report (assumption B.10).

### 6.2 Conditions (identical validation & test splits)
| Condition | Training data |
|---|---|
| A. Baseline | Real training subset only (small, e.g., 20–50 samples/class) |
| B. Augmented | Real training subset + synthetic samples, class-balanced |

### 6.3 Protocol
1. Lock and shuffle the real test set first.
2. Select hyper-parameters once with the validation split; freeze them for final runs.
3. Train both conditions; evaluate both on the identical test set.
4. Sweep synthetic volume for the saturation curve.
5. Emit `results/report.md` + `results/metrics.json`.

## 7. Constraints & Non-Goals
- **CPU-only:** vectorized NumPy/SciPy, scikit-learn; no GPU.
- No Unity / Unreal / Isaac Sim / Docker / large external datasets.
- No real-time, streaming, or deployed system.
- The MVP ends at the evaluation report; no production model is delivered.