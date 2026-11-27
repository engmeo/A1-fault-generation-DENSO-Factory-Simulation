"""Focused Phase-2C tests: F3 overheating / cooling degradation.

Covers the mechanism contract of docs/fault_taxonomy.md section F3 and the
thermal balance of docs/assumptions.md A.3 / B.5:

  1. severity 0 is exactly healthy-equivalent,
  2. same config + same seed is deterministic (bit-identical),
  3. a different seed changes nothing -- F3 is a fully deterministic thermal
     mechanism (no stochastic component; sensor noise stays in the
     simulator), so the output is seed-invariant by design,
  4. increasing severity produces a stronger thermal manifestation,
  5. the thermal steady state shifts UP as expected:
     T_inf = T_amb + (Q_gen + dQ) / (eta_cool * hA),
  6. the transient time constant changes consistently:
     tau' = C / (eta_cool * hA) > tau_th (slower cooling),
  7. the fault is NOT random noise on temperature: the perturbation is a
     smooth, monotone first-order response integrated from the thermal
     balance, exactly reproducible and identical across seeds,
  8. no NaN/Inf,
  9. the output schema stays valid (same channels/lengths, wide-frame
     round trip through the sensor model unchanged).

Also covered: weak current penalty, torque/speed unchanged, onset
(instantaneous step / gradual ramp), provenance metadata, validation.

Run from the repository root with ``python -m pytest tests -q``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from faults import FaultError, OverheatingModel  # noqa: E402
from simulator import DynamicsModel, MachineModel, SensorModel  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "mvp.yaml"
DURATION_S = 600.0        # long enough for the thermal transient
FS_V = 10000.0
FS_T = 100.0
FS_TH = 1.0
EXPECTED_COLUMNS = ["timestamp", "speed", "torque", "current", "temperature",
                    "vibration", "operating_point"]


@pytest.fixture(scope="module")
def ctx():
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    machine = MachineModel(config["machine"])
    op = config["machine"]["operating_points"][0]
    eq = machine.equilibrium(op["rpm"], op["load_nm"])
    dynamics = DynamicsModel(machine, sensor_fs={
        "speed": FS_T, "torque": FS_T, "current": FS_T,
        "temperature": FS_TH, "vibration": FS_V,
    })
    clean, times = dynamics.generate(eq, DURATION_S, seed=42)
    return {"config": config, "machine": machine, "eq": eq, "clean": clean,
            "times": times}


@pytest.fixture(scope="module")
def model():
    return OverheatingModel()


def apply(ctx, model, params, seed=42):
    return model.apply(ctx["clean"], ctx["times"], ctx["eq"], params,
                       DURATION_S, seed, ctx["machine"])


def thermal_constants(ctx):
    th = ctx["machine"].thermal
    return (float(th["cap_j_per_k"]), float(th["hA_w_per_k"]),
            float(th["ambient_c"]))


# ===========================================================================
# 1-2. Contract: severity-0 identity, determinism, input safety
# ===========================================================================

def test_severity_zero_is_exactly_healthy(ctx, model):
    faulted, meta = apply(ctx, model, {"severity": 0.0})
    assert meta.severity == 0.0
    for name, sig in ctx["clean"].items():
        assert np.array_equal(faulted[name], sig)


def test_same_config_and_seed_is_deterministic(ctx, model):
    a, _ = apply(ctx, model, {"severity": 0.6}, seed=42)
    b, _ = apply(ctx, model, {"severity": 0.6}, seed=42)
    for name in ctx["clean"]:
        assert np.array_equal(a[name], b[name])


def test_apply_does_not_mutate_inputs(ctx, model):
    snapshot = {k: np.array(v, copy=True) for k, v in ctx["clean"].items()}
    apply(ctx, model, {"severity": 0.6})
    for name, sig in ctx["clean"].items():
        assert np.array_equal(ctx["clean"][name], snapshot[name])


# ===========================================================================
# 3. Seed semantics: F3 has no stochastic component at all
# ===========================================================================

def test_different_seed_changes_nothing_mechanism_is_deterministic(ctx, model):
    """Requirement 3: the only stochastic layer is the sensor noise, which
    lives in ``simulator.sensors``; the thermal mechanism itself is a
    deterministic ODE, so a different seed must not change the clean output
    (this is what 'seed only affects stochastic components' means for F3)."""
    a, meta_a = apply(ctx, model, {"severity": 0.6}, seed=42)
    b, meta_b = apply(ctx, model, {"severity": 0.6}, seed=43)
    for name in ctx["clean"]:
        assert np.array_equal(a[name], b[name])
    assert meta_a.rng_tags == () and meta_b.rng_tags == ()
    assert meta_a.seed == 42 and meta_b.seed == 43


# ===========================================================================
# 4-5. Severity monotonicity and steady-state direction
# ===========================================================================

def test_increasing_severity_strengthens_manifestation(ctx, model):
    th = ctx["clean"]["temperature"]
    d_final = []
    for s in (0.2, 0.5, 0.9):
        faulted, _ = apply(ctx, model, {"severity": s})
        d_final.append(faulted["temperature"][-1] - th[-1])
    assert 0.0 < d_final[0] < d_final[1] < d_final[2]
    # eta(s) = 1 - s*(1 - eta_min) -> dT_inf is affine in s: check the ratio
    eta_min = 0.60
    r_expected = ((1.0 - 0.9 * (1.0 - eta_min)) ** -1
                  - 1.0) / ((1.0 - 0.2 * (1.0 - eta_min)) ** -1 - 1.0)
    assert d_final[2] / d_final[0] == pytest.approx(r_expected, rel=0.15)


def test_steady_state_shifts_up_in_expected_direction(ctx, model):
    faulted, meta = apply(ctx, model, {"severity": 0.6})
    c_th, h_a, t_amb = thermal_constants(ctx)
    q_gen = ctx["eq"].q_gen
    s = 0.6
    eta = 1.0 - s * (1.0 - 0.60)
    d_q = 0.05 * s * q_gen
    t_inf_expected = t_amb + (q_gen + d_q) / (eta * h_a)
    assert meta.defect["t_inf_faulted_c"] == pytest.approx(t_inf_expected,
                                                           rel=1e-9)
    assert t_inf_expected > meta.defect["t_inf_healthy_c"]   # direction: up
    # the sample (600 s) has approached most of the steady-state offset
    d_observed = faulted["temperature"][-1] - ctx["clean"]["temperature"][-1]
    assert 0.5 * meta.defect["delta_t_steady_state_k"] < d_observed \
        < meta.defect["delta_t_steady_state_k"]


# ===========================================================================
# 6. Thermal transient / time constant consistency
# ===========================================================================

def test_first_step_matches_thermal_balance_exactly(model):
    """Euler step from the onset must equal the balance source term: the
    fault response is integrated from C*dT/dt = Q - eta*hA*(T - T_amb),
    never drawn from a distribution."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    machine = MachineModel(config["machine"])
    op = config["machine"]["operating_points"][0]
    eq = machine.equilibrium(op["rpm"], op["load_nm"])
    dynamics = DynamicsModel(machine, sensor_fs={
        "speed": FS_T, "torque": FS_T, "current": FS_T,
        "temperature": FS_TH, "vibration": FS_V,
    })
    clean, times = dynamics.generate(eq, 3.0, seed=42)
    c_th, h_a, t_amb = thermal_constants({"machine": machine})
    s, eta_min, q_gain = 0.6, 0.60, 0.05
    eta = 1.0 - s * (1.0 - eta_min)
    faulted, _ = model.apply(clean, times, eq,
                             {"severity": s, "onset_time_s": 1.0},
                             3.0, 42, machine)
    d_obs = faulted["temperature"][2] - clean["temperature"][2]
    dt = 1.0 / FS_TH
    source = (q_gain * s * eq.q_gen
              + (1.0 - eta) * h_a * (clean["temperature"][1] - t_amb))
    d_expected = dt * source / c_th
    assert d_obs == pytest.approx(d_expected, rel=1e-9)
    assert d_obs > 0.0


def test_effective_time_constant_changes_consistently(ctx, model):
    """tau' = C/(eta*hA): grows monotonically with severity (slower
    cooling); the fractional approach at a fixed time must lag accordingly."""
    c_th, h_a, _ = thermal_constants(ctx)
    metas = {}
    for s in (0.3, 0.9):
        faulted, meta = apply(ctx, model, {"severity": s})
        eta = 1.0 - s * (1.0 - 0.60)
        assert meta.defect["tau_th_effective_s"] == pytest.approx(
            c_th / (eta * h_a), rel=1e-9)
        metas[s] = meta.defect
    assert metas[0.9]["tau_th_effective_s"] > metas[0.3]["tau_th_effective_s"]
    assert metas[0.3]["tau_th_effective_s"] > metas[0.3]["tau_th_healthy_s"]
    d_lo = (apply(ctx, model, {"severity": 0.3})[0]["temperature"][-1]
            - ctx["clean"]["temperature"][-1])
    d_hi = (apply(ctx, model, {"severity": 0.9})[0]["temperature"][-1]
            - ctx["clean"]["temperature"][-1])
    frac_lo = d_lo / metas[0.3]["delta_t_steady_state_k"]
    frac_hi = d_hi / metas[0.9]["delta_t_steady_state_k"]
    assert frac_hi < frac_lo          # higher severity -> slower approach


# ===========================================================================
# 7. Not random noise: smooth monotone first-order response
# ===========================================================================

def test_perturbation_is_smooth_monotone_not_noise(ctx, model):
    faulted, _ = apply(ctx, model, {"severity": 0.9})
    delta = faulted["temperature"] - ctx["clean"]["temperature"]
    d1, d2 = np.diff(delta), np.diff(delta, n=2)
    assert np.all(d1 >= -1e-12)                    # monotone rise
    assert np.abs(d2).max() < 1e-2                 # no jitter / jumps
    # deterministic: an independent re-run reproduces the identical curve
    again, _ = apply(ctx, model, {"severity": 0.9}, seed=7)
    assert np.array_equal(again["temperature"], faulted["temperature"])


# ===========================================================================
# 8-9. Numerical health and schema
# ===========================================================================

def test_no_nan_or_inf(ctx, model):
    faulted, _ = apply(ctx, model, {"severity": 0.6})
    for name, sig in faulted.items():
        assert np.all(np.isfinite(sig)), name


def test_output_schema_preserved(ctx, model):
    faulted, _ = apply(ctx, model, {"severity": 0.6})
    assert set(faulted) == set(ctx["clean"])
    for name in ctx["clean"]:
        assert len(faulted[name]) == len(ctx["clean"][name])
        assert faulted[name].dtype == np.float64
    sensors = SensorModel(ctx["config"]["sensors"], seed=42)
    frame = sensors.measure(faulted, duration_s=DURATION_S).to_frame(
        operating_point="op0")
    assert list(frame.columns) == EXPECTED_COLUMNS
    assert len(frame) == int(round(DURATION_S * 10000.0))


def test_secondary_coupling_and_unchanged_channels(ctx, model):
    faulted, _ = apply(ctx, model, {"severity": 0.8})
    d_i = faulted["current"][-1] - ctx["clean"]["current"][-1]
    assert 0.0 < d_i < 0.05 * ctx["eq"].current          # weak (taxonomy)
    assert np.array_equal(faulted["torque"], ctx["clean"]["torque"])
    assert np.array_equal(faulted["speed"], ctx["clean"]["speed"])


# ===========================================================================
# Provenance, onset behaviour, validation
# ===========================================================================

def test_faultmeta_provenance(ctx, model):
    faulted, meta = apply(ctx, model, {"severity": 0.6})
    assert meta.fault_id == "F3"
    assert meta.label == "overheating"
    assert meta.severity == 0.6
    assert meta.affected_channels == ("temperature", "current")
    assert meta.defect["mechanism"] == "eta_cool_degradation"
    assert meta.defect["eta_cool_effective"] == pytest.approx(0.76)
    assert meta.defect["delta_t_steady_state_k"] > 0.0
    assert meta.defect["t_inf_faulted_c"] > meta.defect["t_inf_healthy_c"]
    d = meta.to_dict()
    assert d["fault_id"] == "F3" and "params" in d


def test_gradual_onset_is_healthy_before_onset(ctx, model):
    """Before the onset time the degradation factor is exactly 1 (healthy);
    a gradual ramp delays the response compared with an immediate step."""
    th = ctx["clean"]["temperature"]
    prm = {"severity": 0.9, "onset": "gradual", "onset_time_s": 100.0,
           "ramp_duration_s": 200.0}
    faulted, meta = apply(ctx, model, prm)
    assert meta.onset_mode == "gradual"
    assert np.array_equal(faulted["temperature"][:99], th[:99])
    step, _ = apply(ctx, model, {"severity": 0.9, "onset_time_s": 0.0})
    assert faulted["temperature"][-1] < step["temperature"][-1]


def test_instantaneous_step_onset(ctx, model):
    """Taxonomy default: step in eta_cool at the onset time, physics-shaped
    first-order response from the very beginning of the sample."""
    faulted, meta = apply(ctx, model, {"severity": 0.6, "onset_time_s": 0.0})
    assert meta.onset_mode == "instantaneous"
    d1 = faulted["temperature"][1] - ctx["clean"]["temperature"][1]
    d2 = faulted["temperature"][2] - ctx["clean"]["temperature"][2]
    assert d1 > 0.0 and d2 > d1 > 0.0        # rising from the first step


def test_invalid_parameters_raise(ctx, model):
    with pytest.raises(FaultError):
        apply(ctx, model, {"severity": 1.4})
    with pytest.raises(FaultError):
        apply(ctx, model, {"severity": -0.2})
    with pytest.raises(FaultError):
        apply(ctx, model, {"eta_cool_min": 0.0})
    with pytest.raises(FaultError):
        apply(ctx, model, {"eta_cool_min": 1.5})
    with pytest.raises(FaultError):
        apply(ctx, model, {"q_gen_gain": -0.1})
    with pytest.raises(FaultError):
        apply(ctx, model, {"current_gain": -0.01})
    with pytest.raises(FaultError):
        apply(ctx, model, {"onset": "linear"})


