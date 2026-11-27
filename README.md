# A1 — Industrial Fault-Data Generation & Diagnosis (MVP)

Generate **mechanism-based synthetic fault data** for a motor-driven industrial assembly machine, train a CPU-only fault classifier, and measure whether synthetic augmentation beats training on a small labeled (real) set alone.

Pipeline:

```
normal machine simulation
→ mechanism-based fault injection
→ synthetic fault dataset
→ balanced dataset
→ fault classifier
→ evaluation before/after synthetic augmentation
```

## Status

**Phase 1 — normal-machine simulator complete.** Healthy sensor recordings are
generated with coupled, interpretable physics equations and verified end-to-end
(nan/Inf checks, physical ranges, non-constant signals, coupling, determinism).

| Phase | Scope | Status |
|---|---|---|
| 0 | `docs/` + this README (spec, assumptions, fault taxonomy, architecture) | ✅ done |
| 1 | `simulator/` — healthy machine simulation + sensor models | ✅ done |
| 2 | `faults/` — 5 mechanism-based fault injectors | ⏳ planned |
| 3 | `dataset/` — synthetic dataset generation, balancing, splits | ⏳ planned |
| 4 | `models/` — features + scikit-learn fault classifier | ⏳ planned |
| 5 | `experiments/` + `evaluation/` — baseline vs augmented, report | ⏳ planned |

## Documents (Phase 0 deliverables)

- `docs/system_spec.md` — problem definition, I/O, workflow, success metrics, baseline-vs-augmentation experiment design
- `docs/assumptions.md` — established physics **vs** MVP-only simplifications, explicitly separated; nothing in the MVP group is claimed as proven
- `docs/fault_taxonomy.md` — per-fault mechanism contracts (mechanism, sensors, temporal behavior, severity, onset, parameters, limitations); **noise is never a fault**
- `docs/architecture.md` — planned Python module layout, responsibilities, data flow, interfaces

## Target machine & sensors

A motor-driven **industrial assembly machine / production cell**: motor → coupling → bearing-supported shaft → assembly tool, instrumented with:

- rotational speed · motor torque · motor current · temperature · vibration

See `docs/system_spec.md` §1.3–1.4.

## Initial fault classes

healthy, bearing degradation, shaft misalignment, overheating / cooling degradation, sensor drift, intermittent mechanical fault — full contracts in `docs/fault_taxonomy.md`.

## Planned implementation stages (after Phase 0)

1. **Simulator (`simulator/`)** — quasi-steady operating-point model; per-channel signal generation (shaft harmonics, thermal warm-up); programmable sensor noise (SNR) and optional quantization; vectorized NumPy; deterministic RNG.
2. **Faults (`faults/`)** — five mechanism libraries conforming to `docs/fault_taxonomy.md`; unified `FaultModel.apply()` interface; `Injector` applies exactly one fault per sample and stamps labels + parameter traces.
3. **Dataset (`dataset/`)** — sample generator (class × operating point × severity × seed), class balancing with audit, deterministic train/val/test splits, caching under `data/`.
4. **Models (`models/`)** — hand-crafted time/frequency features (RMS, kurtosis, band energies, defect-frequency bands, burst/thermal/drift statistics) + `StandardScaler` + `RandomForestClassifier` (default; MLP optional). CPU-only.
5. **Experiments & evaluation (`experiments/`, `evaluation/`)** — baseline (small real set) vs augmented (real + synthetic) on the same locked real test set; synthetic-volume saturation curve; metrics, confusion matrices, gain charts; final `results/report.md`.

## How the MVP will eventually be executed

```bash
# 1) install CPU-only dependencies (Python ≥ 3.10)
pip install -r requirements.txt

# 2) generate synthetic dataset, balance classes, create splits (Phase 3)
python -m dataset.generation --config configs/mvp.yaml
python -m dataset.balance    --config configs/mvp.yaml

# 3) run baseline vs augmented experiments + evaluation (Phases 4–5)
python -m experiments.run_experiments --config configs/mvp.yaml

# → outputs land in results/: report.md, metrics.json, figures/*.png
```

(Module/CLI names are indicative and may be refined during implementation.)

## Reproducibility

- One global RNG seed per experiment; child generators per component (see `docs/architecture.md` §7).
- Same config + same library versions ⇒ identical data and metrics.
- Library versions are recorded in every report.

## Constraints

- **CPU-only.** NumPy / Pandas / SciPy (as needed) / scikit-learn / matplotlib only.
- **No** GPU · Unity · Unreal · Isaac Sim · Docker · large external datasets.
- Fully offline; data is local CSV/Parquet under `data/`; artifacts under `results/`.

## Repository layout

```
simulator/  faults/  dataset/  models/  experiments/  evaluation/
docs/  data/  results/  configs/  requirements.txt  README.md
```

`data/` and `results/` are generated artifacts (git-ignored from Phase 1 onward).

## Ownership

A1 project team — Phase 0 of the A1 fault-data generation roadmap.