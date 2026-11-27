"""Focused Phase-2A tests: F1 bearing degradation mechanism (faults/bearing.py).

Covers the mechanism contract of docs/fault_taxonomy.md section F1 and
docs/architecture.md section 3.2:

  * severity 0 reproduces the healthy clean signals exactly,
  * determinism (same seed -> bit-identical; seed +1 differs),
  * input clean channels are never mutated,
  * FaultMeta provenance (fault id, defect frequencies, params, seed),
  * vibration is the primary channel: impulsive bursts (kurtosis up),
    resonance-band energy up, impact recurrence at the kinematic defect
    frequency BPFO/BPFI/BSF (assumption A.4) -- never bare white noise,
  * inner-race defect shows shaft-frequency sidebands (load-zone AM),
  * secondary channels: torque/current small mean rise with the exact
    A.1 ratio dI = dTau/kt; slow temperature rise (A.3); speed unchanged,
  * gradual vs instantaneous onset behaviour,
  * parameter validation errors.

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

from faults import (  # noqa: E402
    BearingDegradationModel,
    FaultError,
    defect_frequencies_hz,
)
from simulator import DynamicsModel, MachineModel  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "mvp.yaml"
DURATION_S = 6.0
FS_V = 10000.0
FS_T = 100.0
FS_TH = 1.0


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


def kurtosis(x):
    z = np.asarray(x, dtype=float)
    z = (z - z.mean()) / (z.std() if z.std() > 0 else 1.0)
    return float(np.mean(z ** 4))


@pytest.fixture(scope="module")
def ctx():
    """One healthy clean sample shared by the whole module (fast)."""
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
    return {"machine": machine, "eq": eq, "clean": clean, "times": times}


@pytest.fixture(scope="module")
def model():
    return BearingDegradationModel()


ACTIVE = {"severity": 0.6, "defect_site": "outer",
          "onset": "instantaneous", "onset_time_s": 0.0}


def apply(ctx, model, params, seed=42):
    return model.apply(ctx["clean"], ctx["times"], ctx["eq"], params,
                       DURATION_S, seed, ctx["machine"])


def spectrum(x, fs):
    x = np.asarray(x, dtype=float) - np.mean(x)
    return np.fft.rfftfreq(len(x), 1.0 / fs), np.abs(np.fft.rfft(x))


# ===========================================================================
# 1. Contract: severity-0 identity, determinism, non-mutation, provenance
# ===========================================================================

def test_severity_zero_reproduces_healthy_exactly(ctx, model):
    faulted, _ = apply(ctx, model, {"severity": 0.0})
    for name, sig in ctx["clean"].items():
        assert np.array_equal(faulted[name], sig)


def test_determinism_same_seed_and_seed_sensitivity(ctx, model):
    a, meta_a = apply(ctx, model, ACTIVE, seed=42)
    b, meta_b = apply(ctx, model, ACTIVE, seed=42)
    c, _ = apply(ctx, model, ACTIVE, seed=43)
    for name in ctx["clean"]:
        assert np.array_equal(a[name], b[name])
    assert any(not np.array_equal(a[name], c[name]) for name in ctx["clean"])
    assert meta_a.seed == meta_b.seed == 42


def test_apply_does_not_mutate_inputs(ctx, model):
    snapshot = {k: np.array(v, copy=True) for k, v in ctx["clean"].items()}
    apply(ctx, model, ACTIVE)
    for name, sig in ctx["clean"].items():
        assert np.array_equal(ctx["clean"][name], snapshot[name])


def test_faultmeta_provenance(ctx, model):
    _, meta = apply(ctx, model, ACTIVE)
    assert meta.fault_id == "F1"
    assert meta.label == "bearing_degradation"
    assert meta.severity == 0.6
    assert meta.onset_mode == "instantaneous"
    assert meta.seed == 42
    assert meta.affected_channels == ("vibration", "torque", "current",
                                      "temperature")
    freqs = defect_frequencies_hz(
        8, 39, 7.5, 15, meta.defect["f_shaft_hz"])
    assert meta.defect["f_shaft_hz"] == pytest.approx(ctx["eq"].f_shaft)
    for key in ("bpfo_hz", "bpfi_hz", "bsf_hz", "ftf_hz"):
        assert meta.defect[key] == pytest.approx(freqs[key])
    assert meta.defect["f_defect_hz"] == pytest.approx(freqs["bpfo_hz"])
    d = meta.to_dict()
    assert d["fault_id"] == "F1" and "params" in d


def test_invalid_severity_and_site_raise(ctx, model):
    with pytest.raises(FaultError):
        apply(ctx, model, {"severity": 1.5})
    with pytest.raises(FaultError):
        apply(ctx, model, {"severity": -0.1})
    with pytest.raises(FaultError):
        apply(ctx, model, {"defect_site": "cage"})


# ===========================================================================
# 2. Primary channel: vibration mechanism (A.4, A.5)
# ===========================================================================

def test_vibration_rms_and_kurtosis_rise(ctx, model):
    faulted, _ = apply(ctx, model, ACTIVE)
    assert rms(faulted["vibration"]) > 1.1 * rms(ctx["clean"]["vibration"])
    assert kurtosis(faulted["vibration"]) > kurtosis(ctx["clean"]["vibration"])


def test_vibration_rms_monotone_in_severity(ctx, model):
    rms_by_s = []
    for s in (0.2, 0.5, 0.9):
        faulted, _ = apply(ctx, model, {**ACTIVE, "severity": s})
        rms_by_s.append(rms(faulted["vibration"]))
    assert rms_by_s[0] < rms_by_s[1] < rms_by_s[2]


def test_impulsive_bursts_excite_resonance_band(ctx, model):
    """A.4/A.5: bursts ring at the structural resonance, not flat noise."""
    faulted, meta = apply(ctx, model, ACTIVE)
    fs_v = (len(ctx["clean"]["vibration"]) - 1) / DURATION_S
    freqs, spec = spectrum(faulted["vibration"], fs_v)
    _, spec_h = spectrum(ctx["clean"]["vibration"], fs_v)
    f_res = meta.defect["f_resonance_hz"]
    band = (freqs >= f_res - 400.0) & (freqs <= f_res + 400.0)
    assert spec[band].sum() > 1.5 * spec_h[band].sum()
    # energy concentrated around the resonance, not white across the band
    far = (freqs >= 100.0) & (freqs <= 1000.0)
    ratio_fault = spec[band].sum() / spec[far].sum()
    ratio_healthy = spec_h[band].sum() / spec_h[far].sum()
    assert ratio_fault > ratio_healthy


@pytest.mark.parametrize("site,site_key", [
    ("outer", "bpfo_hz"), ("inner", "bpfi_hz"), ("ball", "bsf_hz"),
])
def test_impact_recurrence_at_kinematic_defect_frequency(
        ctx, model, site, site_key):
    """Burst train recurs at BPFO/BPFI/BSF: a spectral line in x^2 (A.4)."""
    faulted, meta = apply(ctx, model, {**ACTIVE, "defect_site": site})
    f_def = defect_frequencies_hz(
        8, 39, 7.5, 15, ctx["eq"].f_shaft)[site_key]
    assert meta.defect["f_defect_hz"] == pytest.approx(f_def)
    fs_v = (len(ctx["clean"]["vibration"]) - 1) / DURATION_S
    f2, sp2 = spectrum(np.asarray(faulted["vibration"]) ** 2, fs_v)
    _, sp2h = spectrum(np.asarray(ctx["clean"]["vibration"]) ** 2, fs_v)
    near = np.abs(f2 - f_def) <= 2.0
    assert sp2[near].max() > 3.0 * sp2h[near].max()


def test_inner_race_defect_shows_shaft_sidebands(ctx, model):
    """Load-zone AM at f_r -> sidebands around the defect line (F1)."""
    fs_v = (len(ctx["clean"]["vibration"]) - 1) / DURATION_S
    f_shaft = ctx["eq"].f_shaft
    faulted, meta = apply(ctx, model,
                          {**ACTIVE, "defect_site": "inner", "severity": 0.9})
    f_def = meta.defect["f_defect_hz"]
    f2, sp2 = spectrum(np.asarray(faulted["vibration"]) ** 2, fs_v)
    healthy, _ = apply(ctx, model, {"severity": 0.0, "defect_site": "inner"})
    _, sp2h = spectrum(np.asarray(healthy["vibration"]) ** 2, fs_v)
    sb = np.abs(f2 - (f_def + f_shaft)) <= 2.0
    assert sp2[sb].max() > 2.0 * sp2h[sb].max()


def test_kurtosis_rises_then_flattens(ctx, model):
    """Taxonomy F1: impulsiveness rises early/mid, then saturates as the
    strike rate saturates (every crossing strikes) and the broadband floor
    dominates -- the severity increments must decrease."""
    kurt = {}
    for s in (0.3, 0.6, 1.0):
        faulted, _ = apply(ctx, model, {**ACTIVE, "severity": s})
        kurt[s] = kurtosis(faulted["vibration"])
    assert kurt[0.3] > kurtosis(ctx["clean"]["vibration"])
    assert kurt[0.6] > kurt[0.3]
    assert (kurt[1.0] - kurt[0.6]) < (kurt[0.6] - kurt[0.3])


# ===========================================================================
# 3. Secondary channels: friction -> torque/current (A.1, A.2), heat (A.3)
# ===========================================================================

def test_secondary_torque_current_rise_and_a1_ratio(ctx, model):
    faulted, _ = apply(ctx, model, ACTIVE)
    d_tau = np.mean(faulted["torque"]) - np.mean(ctx["clean"]["torque"])
    d_i = np.mean(faulted["current"]) - np.mean(ctx["clean"]["current"])
    assert d_tau > 0.0
    assert d_i > 0.0
    kt = ctx["machine"].params["kt_nm_per_a"]
    # the same torque perturbation maps to current through I = tau/kt (A.1)
    assert d_i == pytest.approx(d_tau / kt, rel=1e-9)
    # secondary == small (taxonomy: 'slight ripple, small' mean rise)
    assert d_tau < 0.2 * ctx["eq"].tau_elec


def test_temperature_slow_rise_and_speed_unchanged(ctx, model):
    faulted, _ = apply(ctx, model, ACTIVE)
    assert (faulted["temperature"][-1]
            >= ctx["clean"]["temperature"][-1])
    assert (faulted["temperature"][-1]
            > ctx["clean"]["temperature"][-1] + 1e-6)
    assert np.array_equal(faulted["speed"], ctx["clean"]["speed"])


# ===========================================================================
# 4. Onset behaviour (taxonomy section 0 / F1)
# ===========================================================================

def test_gradual_onset_is_healthy_before_onset(ctx, model):
    """Before onset_time_s the mechanism contributes nothing (incipient)."""
    prm = {"severity": 0.9, "onset": "gradual", "onset_time_s": 1.0,
           "ramp_duration_s": 2.0}
    faulted, meta = apply(ctx, model, prm)
    assert meta.onset_mode == "gradual"
    i_before = int(round(0.9 * FS_V))
    assert np.array_equal(faulted["vibration"][:i_before],
                          ctx["clean"]["vibration"][:i_before])


def test_instantaneous_onset_active_immediately(ctx, model):
    prm = {"severity": 0.9, "onset": "instantaneous", "onset_time_s": 0.0}
    faulted, meta = apply(ctx, model, prm)
    assert meta.onset_mode == "instantaneous"
    assert rms(faulted["vibration"]) > 1.2 * rms(ctx["clean"]["vibration"])


# ===========================================================================
# 5. Defect-frequency kinematics helper (A.4)
# ===========================================================================

def test_defect_frequencies_formula():
    fr = 24.1667
    freqs = defect_frequencies_hz(8, 39, 7.5, 15, fr)
    ratio = (7.5 / 39.0) * np.cos(np.radians(15.0))
    assert freqs["bpfo_hz"] == pytest.approx(4.0 * fr * (1.0 - ratio))
    assert freqs["bpfi_hz"] == pytest.approx(4.0 * fr * (1.0 + ratio))
    assert freqs["bsf_hz"] == pytest.approx(
        (39.0 / 15.0) * fr * (1.0 - ratio ** 2))
    assert freqs["ftf_hz"] == pytest.approx(0.5 * fr * (1.0 - ratio))
    assert freqs["bpfi_hz"] > freqs["bpfo_hz"]


