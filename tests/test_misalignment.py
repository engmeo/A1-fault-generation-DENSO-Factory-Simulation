"""Focused Phase-2B tests: F2 shaft misalignment (faults/misalignment.py).

Covers the mechanism contract of docs/fault_taxonomy.md section F2:

  1. severity 0 gives healthy-equivalent output (exact healthy copy),
  2. same seed/config gives bit-identical output,
  3. a different seed changes only the stochastic components (harmonic
     phases) -- the *added* spectrum magnitudes are seed-invariant,
  4. increasing severity raises the intended manifestation (shaft-harmonic
     lines grow monotonically),
  5. characteristic misalignment spectral content: lines at 1x..N x f_shaft
     with the 2x/1x ratio reacting to the angular-vs-parallel mix,
  6. not arbitrary white noise: the added vibration energy is concentrated
     on the shaft-harmonic bins, with the documented harmonic rolloff,
  7. no NaN/Inf,
  8. output schema stays valid (same channels, same lengths, wide-frame
     round trip through the sensor model unchanged).

Also covered: secondary torque/current rise with the exact A.1 ratio,
mild temperature rise, unchanged (controlled) speed, onset behaviour,
provenance metadata and parameter validation.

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

from faults import FaultError, ShaftMisalignmentModel  # noqa: E402
from simulator import DynamicsModel, MachineModel, SensorModel  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "mvp.yaml"
DURATION_S = 6.0
FS_V = 10000.0
FS_T = 100.0
FS_TH = 1.0
EXPECTED_COLUMNS = ["timestamp", "speed", "torque", "current", "temperature",
                    "vibration", "operating_point"]


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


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
            "times": times, "f_shaft": eq.f_shaft,
            "bins": {k: int(round(k * eq.f_shaft * DURATION_S))
                     for k in range(1, 7)}}


@pytest.fixture(scope="module")
def model():
    return ShaftMisalignmentModel()


ACTIVE = {"severity": 0.8, "misalign_type": "mixed"}


def apply(ctx, model, params, seed=42):
    return model.apply(ctx["clean"], ctx["times"], ctx["eq"], params,
                       DURATION_S, seed, ctx["machine"])


def added_spectrum(ctx, faulted):
    """Complex spectrum of the injected component (FFT is linear, so
    ``rfft(faulted) - rfft(healthy)`` isolates exactly what the mechanism
    added; the shaft harmonics are bin-centred, so there is no leakage)."""
    vib_h = np.asarray(ctx["clean"]["vibration"]) - np.mean(ctx["clean"]["vibration"])
    vib_f = np.asarray(faulted["vibration"]) - np.mean(faulted["vibration"])
    return (np.fft.rfft(vib_f) - np.fft.rfft(vib_h)).real, \
           (np.fft.rfft(vib_f) - np.fft.rfft(vib_h)).imag


def line_amp(ctx, faulted, k):
    re, im = added_spectrum(ctx, faulted)
    return float(np.hypot(re[ctx["bins"][k]], im[ctx["bins"][k]]))


# ===========================================================================
# 1-2. Contract: severity-0 identity, determinism
# ===========================================================================

def test_severity_zero_reproduces_healthy_exactly(ctx, model):
    faulted, meta = apply(ctx, model, {"severity": 0.0})
    assert meta.severity == 0.0
    for name, sig in ctx["clean"].items():
        assert np.array_equal(faulted[name], sig)


def test_determinism_same_seed_and_config(ctx, model):
    a, _ = apply(ctx, model, ACTIVE, seed=42)
    b, _ = apply(ctx, model, ACTIVE, seed=42)
    for name in ctx["clean"]:
        assert np.array_equal(a[name], b[name])


# ===========================================================================
# 3. Different seed changes only the stochastic components (phases)
# ===========================================================================

def test_different_seed_changes_only_stochastic_components(ctx, model):
    a, _ = apply(ctx, model, ACTIVE, seed=42)
    b, _ = apply(ctx, model, ACTIVE, seed=43)
    # time series differ (phases rotated)...
    assert any(not np.array_equal(a[n], b[n]) for n in ctx["clean"])
    # ...but the added spectrum magnitudes are identical (amplitudes are
    # deterministic; only sin() phases are drawn from the child RNG).
    mag_a = added_spectrum(ctx, a)
    mag_b = added_spectrum(ctx, b)
    amp_a = np.hypot(mag_a[0], mag_a[1])
    amp_b = np.hypot(mag_b[0], mag_b[1])
    assert np.allclose(amp_a, amp_b, rtol=1e-9, atol=1e-9)


# ===========================================================================
# 4. Severity monotonicity on the intended manifestation
# ===========================================================================

@pytest.mark.parametrize("k", [1, 2])
def test_harmonic_lines_grow_with_severity(ctx, model, k):
    amps = [line_amp(ctx, apply(ctx, model,
                                {**ACTIVE, "severity": s})[0], k)
            for s in (0.2, 0.5, 0.9)]
    assert amps[0] < amps[1] < amps[2]
    # amplitude is linear in severity (vib_exp = 1): a(0.9)/a(0.2) ~ 4.5
    assert amps[2] / amps[0] == pytest.approx(0.9 / 0.2, rel=0.05)


def test_vibration_rms_rises_with_severity(ctx, model):
    rms_h = rms(ctx["clean"]["vibration"])
    assert rms(apply(ctx, model, {**ACTIVE, "severity": 0.8})[0]["vibration"]) \
        > 1.05 * rms_h


# ===========================================================================
# 5-6. Characteristic spectra / mechanism, not white noise
# ===========================================================================

def test_added_content_is_shaft_harmonic_locked(ctx, model):
    """Requirement 6: the mechanism adds shaft-harmonic lines, not noise."""
    faulted, meta = apply(ctx, model, ACTIVE)
    re, im = added_spectrum(ctx, faulted)
    mag = np.hypot(re, im)
    harm_bins = np.array([ctx["bins"][k] for k in range(1, meta.defect[
        "harmonics_hz"].__len__() + 1)])
    mask = np.ones(len(mag), dtype=bool)
    mask[harm_bins] = False
    off = mag[mask]
    on = mag[harm_bins]
    # harmonic lines dominate the added content (quasi-stationary forcing)
    assert on.sum() > 50.0 * off.sum()


def test_harmonic_rolloff_of_higher_orders(ctx, model):
    """Documented rolloff: 3x < 2x and the k>=3 ratio matches (2/k)^rolloff."""
    faulted, meta = apply(ctx, model, ACTIVE)
    a2, a3 = line_amp(ctx, faulted, 2), line_amp(ctx, faulted, 3)
    assert a3 < a2
    rolloff = meta.params["harmonic_rolloff"]
    assert a3 / a2 == pytest.approx((2.0 / 3.0) ** rolloff, rel=0.05)


def test_2x_over_1x_reacts_to_angular_vs_parallel_mix(ctx, model):
    """The 2x/1x ratio is the taxonomy's angular-vs-parallel knob."""
    r = {}
    for mtype in ("parallel", "mixed", "angular"):
        faulted, meta = apply(ctx, model,
                              {**ACTIVE, "misalign_type": mtype})
        r[mtype] = (line_amp(ctx, faulted, 2) / line_amp(ctx, faulted, 1),
                    meta.defect["ratio_21_effective"])
    assert r["parallel"][1] > r["angular"][1]
    assert r["mixed"][1] == pytest.approx(
        0.5 * (r["parallel"][1] + r["angular"][1]))
    for mtype in ("parallel", "mixed", "angular"):
        assert r[mtype][0] == pytest.approx(r[mtype][1], rel=0.02)


def test_speed_scaling_exponent_is_documented(ctx, model):
    """Forcing ~ (omega/omega_ref)^speed_exp, recorded in the provenance."""
    faulted_hi, meta_hi = apply(ctx, model, {**ACTIVE, "speed_exp": 2.0})
    omega_ref = meta_hi.params["omega_ref_rad_s"]
    expected = (meta_hi.defect["omega_rad_s"] / omega_ref) ** 2.0
    assert meta_hi.defect["speed_factor"] == pytest.approx(expected)
    faulted_flat, _ = apply(ctx, model, {**ACTIVE, "speed_exp": 0.0})
    # line amplitudes scale exactly by the speed factor (same phases, seed)
    assert line_amp(ctx, faulted_hi, 1) == pytest.approx(
        line_amp(ctx, faulted_flat, 1) * expected, rel=1e-9)


# ===========================================================================
# 7-8. Numerical health and schema
# ===========================================================================

def test_no_nan_or_inf(ctx, model):
    faulted, _ = apply(ctx, model, ACTIVE)
    for name, sig in faulted.items():
        assert np.all(np.isfinite(sig)), name


def test_output_schema_preserved(ctx, model):
    faulted, _ = apply(ctx, model, ACTIVE)
    assert set(faulted) == set(ctx["clean"])
    for name in ctx["clean"]:
        assert len(faulted[name]) == len(ctx["clean"][name])
        assert faulted[name].dtype == np.float64
    # wide-frame round trip through the Phase-1 sensor chain is unchanged
    sensors = SensorModel(ctx["config"]["sensors"], seed=42)
    record = sensors.measure(faulted, duration_s=DURATION_S)
    frame = record.to_frame(operating_point="op0")
    assert list(frame.columns) == EXPECTED_COLUMNS
    assert len(frame) == int(round(DURATION_S * 10000.0))


def test_speed_unchanged_and_secondary_channels_rise(ctx, model):
    faulted, _ = apply(ctx, model, ACTIVE)
    assert np.array_equal(faulted["speed"], ctx["clean"]["speed"])
    d_tau = np.mean(faulted["torque"]) - np.mean(ctx["clean"]["torque"])
    d_i = np.mean(faulted["current"]) - np.mean(ctx["clean"]["current"])
    assert d_tau > 0.0 and d_i > 0.0
    kt = ctx["machine"].params["kt_nm_per_a"]
    assert d_i == pytest.approx(d_tau / kt, rel=1e-9)          # A.1
    assert d_tau < 0.2 * ctx["eq"].tau_elec                    # 'small'
    d_T = faulted["temperature"][-1] - ctx["clean"]["temperature"][-1]
    assert 0.0 < d_T < 2.0                                     # mild, slow


# ===========================================================================
# Provenance, onset behaviour, input safety, validation
# ===========================================================================

def test_faultmeta_provenance(ctx, model):
    faulted, meta = apply(ctx, model, ACTIVE)
    assert meta.fault_id == "F2"
    assert meta.label == "shaft_misalignment"
    assert meta.severity == 0.8
    assert meta.onset_mode == "instantaneous"
    assert meta.seed == 42
    assert meta.affected_channels == ("vibration", "torque", "current",
                                      "temperature")
    assert meta.defect["f_shaft_hz"] == pytest.approx(ctx["eq"].f_shaft)
    assert meta.defect["misalign_type"] == "mixed"
    assert len(meta.defect["harmonics_hz"]) == meta.params["harmonics"]
    assert len(meta.defect["harmonic_amplitudes"]) == meta.params["harmonics"]
    d = meta.to_dict()
    assert d["fault_id"] == "F2" and "params" in d


def test_apply_does_not_mutate_inputs(ctx, model):
    snapshot = {k: np.array(v, copy=True) for k, v in ctx["clean"].items()}
    apply(ctx, model, ACTIVE)
    for name, sig in ctx["clean"].items():
        assert np.array_equal(ctx["clean"][name], snapshot[name])


def test_gradual_onset_is_healthy_before_onset(ctx, model):
    """Coupling-loosening scenario: before onset_time_s, exact healthy."""
    prm = {**ACTIVE, "onset": "gradual", "onset_time_s": 1.0,
           "ramp_duration_s": 2.0}
    faulted, meta = apply(ctx, model, prm)
    assert meta.onset_mode == "gradual"
    i_before = int(round(0.9 * FS_V))
    assert np.array_equal(faulted["vibration"][:i_before],
                          ctx["clean"]["vibration"][:i_before])


def test_instantaneous_onset_active_from_start(ctx, model):
    faulted, meta = apply(ctx, model, {**ACTIVE, "onset": "instantaneous",
                                       "onset_time_s": 0.0})
    assert meta.onset_mode == "instantaneous"
    i_early = int(round(0.5 * FS_V))
    early = faulted["vibration"][:i_early] - ctx["clean"]["vibration"][:i_early]
    assert np.abs(early).max() > 0.1 * rms(ctx["clean"]["vibration"])


def test_invalid_parameters_raise(ctx, model):
    with pytest.raises(FaultError):
        apply(ctx, model, {"severity": 1.2})
    with pytest.raises(FaultError):
        apply(ctx, model, {"severity": -0.2})
    with pytest.raises(FaultError):
        apply(ctx, model, {"misalign_type": "bent_shaft"})
    with pytest.raises(FaultError):
        apply(ctx, model, {"speed_exp": -1.0})
    with pytest.raises(FaultError):
        apply(ctx, model, {"harmonics": 0})
    with pytest.raises(FaultError):
        apply(ctx, model, {"harmonics": 300})   # exceeds vibration Nyquist


