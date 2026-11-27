# A1 — Python Architecture (planned)

> Phase-0 document: module layout, responsibilities, and data flow. Implementation starts in Phase 1. Names may be refined during implementation; the module boundaries below are contractual.

## 1. Design principles

1. **Mechanism-first faults.** Every fault class lives in `faults/` behind one interface; adding a fault *means* adding a mechanism module, never "adding noise".
2. **Clean boundaries.** `simulator/` does not know about fault classes; `models/` and `evaluation/` are agnostic about data provenance (real vs synthetic), so they stay reusable for a future real dataset.
3. **Determinism.** One global seed; every stochastic component derives its own RNG from it; splits and cached artifacts are reproducible.
4. **CPU-only.** Vectorized NumPy/SciPy; scikit-learn models only; no GPU libraries.
5. **Config-driven.** One YAML deck drives generation → evaluation.

## 2. Repository layout

```
A1/
├── simulator/        # nominal healthy machine + sensor models
├── faults/           # mechanism-based fault injection (exactly one fault/sample)
├── dataset/          # sample assembly, balancing, deterministic splits, caching
├── models/           # feature extraction + scikit-learn classifier
├── experiments/      # baseline vs augmented orchestration
├── evaluation/       # metrics, plots, report
├── docs/             # system_spec, assumptions, fault_taxonomy, architecture
├── data/             # generated datasets & split artifacts  (git-ignored)
├── results/          # model artifacts, metrics, figures, report (git-ignored)
├── configs/          # YAML experiment decks (e.g., mvp.yaml)
├── requirements.txt
└── README.md
```

## 3. Module responsibilities

### 3.1 `simulator/` — nominal machine simulation
Outputs **healthy sensor recordings** for a configured operating point.
- `machine.py` — `MachineModel`: motor torque constant, rotor inertia, friction coefficients, thermal capacitance/resistance; computes the equilibrium operating point (speed, torque, current, base temperature).
- `signal_gen.py` — generates per-channel time series *around* equilibrium: shaft-modulated vibration floor (harmonics + low-level broadband), DC references for current/torque/speed, thermal warm-up curve.
- `sensors.py` — `SensorModel`: per-channel sampling rate, units, additive Gaussian noise (SNR dB), optional quantization/saturation; returns a unified `SensorRecord`.
- **Owns:** healthy references and channel metadata; **never** knows fault classes.

### 3.2 `faults/` — mechanism-based fault injection
Implements `docs/fault_taxonomy.md` — one module per fault class, each with an explicit mechanism.
- `base.py` — `FaultModel` interface: `apply(record, params, rng) -> record`; exposes `name`, `affected_channels`, severity→parameter mapping.
- `bearing_degradation.py` (F1) · `misalignment.py` (F2) · `overheating.py` (F3) · `sensor_drift.py` (F4) · `intermittent.py` (F5).
- `injector.py` — applies **exactly one** fault per sample (assumption B.2) and tags the sample with its label + full parameter trace (severity, onset, seed).
- **Owns:** fault mechanisms, label semantics, and the "no noise as fault" enforcement.

### 3.3 `dataset/` — dataset assembly, balancing, splits
- `generation.py` — loops over (class × operating point × severity × seed), calls `simulator` + `injector`, writes labeled recordings to `data/`.
- `balance.py` — class balancing: minority oversampling and/or stratified undersampling to a target cardinality; emits an audit (pre/post counts per class).
- `splits.py` — deterministic train/validation/test split indices (grouped by sample identity), cached to disk; guarantees synthetic generation never touches the locked real test set.
- **Owns:** the labeled, balanced, split data contract.

### 3.4 `models/` — features & classifier
- `features.py` — feature extraction per sample/channel:
  - time domain: RMS, kurtosis, crest factor, peak-to-peak, zero crossings;
  - frequency domain: FFT band energies, shaft 1×/2× harmonic amplitudes, bearing defect-frequency band-energy features (BPFO/BPFI/BSF windows), windowed burst statistics (for F5);
  - slow channels: temperature slope/plateau statistics (F3), drift-shape statistics (F4).
  - Returns `(X, y, feature_names)` — provenance-agnostic.
- `classifier.py` — scikit-learn pipeline: `StandardScaler` + `RandomForestClassifier` (default; CPU-only MLP optional). Hyper-parameters are chosen **once** on the validation split, then frozen.
- **Owns:** featurization and classification; does not care where the data came from.

### 3.5 `experiments/` — orchestration
- `run_experiments.py` — the two-condition study from `docs/system_spec.md` §6:
  1. baseline: fit on the real training subset only;
  2. augmented: fit on real + balanced synthetic samples;
  3. evaluate both on the locked real test set;
  4. sweep synthetic volume (saturation curve);
  5. persist config, seeds, library versions, and results.
- **Owns:** experiment bookkeeping only; zero modeling logic.

### 3.6 `evaluation/` — metrics & reporting
- `metrics.py` — balanced accuracy, macro-F1, per-class precision/recall, confusion matrices (scikit-learn + custom summaries).
- `plots.py` — confusion matrices (A vs B), augmentation-gain bar chart, per-class recall Δ, saturation curve, sample-signal previews, dataset-plausibility checks.
- `report.py` — assembles `results/report.md` + `results/metrics.json`.
- **Owns:** result-interpretation artifacts.

## 4. Data flow (end to end)

```
configs/mvp.yaml
      │
      ▼
simulator/ ──▶ healthy SensorRecord(s) per operating point
      │
      ▼
faults/injector.py ──▶ exactly one mechanism/sample ──▶ (label, SensorRecord, fault_meta)
      │
      ▼
dataset/generation.py ──▶ data/ labeled raw recordings
      │
      ▼
dataset/balance.py + splits.py ──▶ balanced train/val/test + cached X, y
      │
      ▼
models/features.py ──▶ (X_train, X_val, X_test), y, feature_names
      │
      ├──────────────▶ models/classifier.py  [baseline:  real train only]
      └──────────────▶ models/classifier.py  [augmented: real + synthetic]
      │
      ▼
evaluation/ ──▶ results/report.md + results/metrics.json + figures/*.png
```

## 5. Key interfaces (signatures only — no implementation in Phase 0)

```python
# simulator
class SensorRecord:
    channels: dict[str, np.ndarray]      # name -> time series
    fs:       dict[str, float]           # sampling rates
    meta:     dict                       # units, operating point, seeds

class MachineModel:
    def simulate(config: dict) -> SensorRecord

class SensorModel:
    def forward(signal: np.ndarray, fs: float, snr_db: float, seed: int) -> np.ndarray

# faults
class FaultModel(ABC):
    name: str
    affected_channels: list[str]
    def apply(self, record: SensorRecord, params: dict, rng) -> SensorRecord

class Injector:
    def inject(self, record, fault_id, severity, params, rng) -> tuple[Label, SensorRecord, FaultMeta]

# dataset
class DatasetGenerator:
    def generate(self, deck: dict) -> list[tuple[Label, SensorRecord, FaultMeta]]
class Balancer:
    def balance(self, X, y) -> tuple[X_bal, y_bal, AuditDict]
class Splitter:
    def split(self, indices, fractions, seed) -> (idx_tr, idx_va, idx_te)

# models
class FeatureExtractor:
    def transform(self, records, feature_names) -> tuple[X, y, list[str]]
class ClassifierPipeline:
    def fit(self, X, y); def predict(self, X); def predict_proba(self, X)

# experiments / evaluation
class Experiment:
    def run(self, config: dict) -> dict          # all metrics + artifact paths
class Evaluator:
    def evaluate(self, y_true, y_pred) -> dict
    def report(self, results: dict) -> list[str] # written artifact paths
```

## 6. Configuration style (representative keys of `configs/mvp.yaml`)

```yaml
machine:
  rated_speed_rpm: 1450
  base_load_nm: 12.0
  inertia: 0.05
  friction: 0.02
  ambient_c: 25.0
  thermal: {cap: 4000.0, hA: 25.0}

sensors:
  speed:        {fs: 100,   snr_db: 40}
  torque:       {fs: 100,   snr_db: 40}
  current:      {fs: 100,   snr_db: 40}
  temperature:  {fs: 1,     snr_db: 45}
  vibration:    {fs: 10000, snr_db: 30}

faults:
  bearing:       {defect_site: outer, geometry: {n: 8, D_mm: 39, d_mm: 7.5, phi_deg: 15}}
  misalignment:  {onset: instantaneous}
  overheating:   {range: {eta_cool: [0.6, 1.0]}}
  drift:         {channel: temperature, family: ramp}
  intermittent:  {lambda_range: [5, 60]}

dataset:
  samples_per_class: 500
  duration_s: 60
  operating_points: [{rpm: 1200, load_nm: 10}, {rpm: 1450, load_nm: 12}]
  balance: {method: min_count_oversample}
  splits: {train: 0.7, val: 0.15, test: 0.15}
  seed: 42

experiment:
  real_samples_per_class: 30
  synthetic_sweep: [100, 500, 1000, 5000]
  classifier: {model: RandomForest, max_depth: 12, n_estimators: 200}
```

(Values are illustrative defaults to be tuned in Phase 1.)

## 7. Determinism policy
- One top-level seed (config `dataset.seed`); every stochastic component derives `np.random.default_rng(seed ^ component_tag)`.
- Split indices and fault-event timestamps derive from these child generators.
- Environment versions (python, numpy, scipy, sklearn) are recorded into every report and results JSON.

## 8. Architecture non-goals
- No streaming/online architecture; everything runs offline in batches.
- No deployment/serving components.
- No GPU/distributed execution, no Docker, no cloud data pipelines.
- Storage is local CSV/Parquet under `data/`; no external dataset ingestion.