# SPDX-License-Identifier: MIT
"""Tests for F4 — sensor drift (mechanism-contract compliance + unit behaviour).

Scope (Phase 2 — `faults/`): verify that the sensor-drift injector is a pure
measurement artifact on exactly one targeted channel, with a monotone ramp/offset
character, and that unrelated channels are untouched (per docs/fault_taxonomy.md
§F4 and the mechanism→manifestation matrix).

These are unit tests for the *fault injector contract*; they do not depend on a
concrete `faults/` implementation existing yet. When `faults/drift.py` is added,
point `DRIFT_SUT` at the real `SensorDriftInjector.apply(...)` and expand coverage.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from simulator.machine import MachineModel
from simulator.dynamics import DynamicsModel
from simulator.sensors import SensorModel, SensorRecord

# ---------------------------------------------------------------------------
# Config shim — mirrors `configs/mvp.yaml` for the channels/structs we need.
# ---------------------------------------------------------------------------
BASE_CONFIG: dict[str, Any] = {
    "seed": 42,
    "duration_s": 60.0,
    "machine": {
        "rated_speed_rpm": 1450.0,
        "rated_current_a": 30.0,
        "inertia_kgm2": 0.05,
        "kt_nm_per_a": 1.2,
        "r_a_ohm": 0.4,
        "b_viscous_nms_per_rad": 0.02,
        "tau_coulomb_nm": 0.35,
        "i_noload_a": 1.6,
        "coup_loss_coeff": 0.004,
        "thermal": {
            "cap_j_per_k": 4000.0,
            "hA_w_per_k": 25.0,
            "ambient_c": 25.0,
        },
        "operating_points": [{"rpm": 1200, "load_nm": 10.0}, {"rpm": 1450, "load_nm": 12.0}],
    },
    "dynamics": {
        "torque_ripple_1x": 0.015,
        "torque_ripple_2x": 0.006,
        "process_fluct_frac": 0.004,
        "speed_reg_frac": 0.0015,
        "speed_coupling": 0.5,
        "harmonics": 6,
        "ratio_21": 0.20,
        "harmonic_rolloff": 1.4,
        "vib_1x_coeff": 1.0e-4,
        "vib_load_exp": 0.5,
        "vib_ref_load_nm": 12.0,
        "vib_bb_frac": 0.16,
        "initial_temp_frac": 0.1,
    },
    "sensors": {
        "speed": {"fs": 100.0, "snr_db": 50.0, "unit": "rpm", "min": 0.0, "max": 3000.0},
        "torque": {"fs": 100.0, "snr_db": 50.0, "unit": "N*m", "min": 0.0, "max": 100.0},
        "current": {"fs": 100.0, "snr_db": 50.0, "unit": "A", "min": 0.0, "max": 100.0},
        "temperature": {"fs": 1.0, "snr_db": 50.0, "unit": "degC", "min": -40.0, "max": 150.0},
        "vibration": {"fs": 10000.0, "snr_db": 25.0, "unit": "m/s2", "min": -200.0, "max": 200.0},
    },
}


def _healthy_record(config: dict[str, Any], op_idx: int = 0, seed: int | None = None) -> SensorRecord:
    """Generate one healthy (no-fault) recording using the simulator stack.

    This is the *baseline* against which drift injection is verified: the fault
    must manifest as a difference on exactly one channel only.
    """
    cfg = dict(config)
    seed = int(seed if seed is not None else cfg["seed"])
    machine = MachineModel(cfg["machine"])
    sensors = SensorModel(cfg["sensors"], seed=seed)
    dynamics = DynamicsModel(machine, cfg["dynamics"], sensor_fs=sensors.fs)
    op = cfg["machine"]["operating_points"][op_idx]
    eq = machine.equilibrium(float(op["rpm"]), float(op["load_nm"]))
    clean, _t = dynamics.generate(eq, float(cfg["duration_s"]), seed=seed)
    return sensors.measure(clean, duration_s=float(cfg["duration_s"]))


def _frame_for(record: SensorRecord, channel: str) -> np.ndarray:
    """Return a single channel aligned onto the master (vibration) time grid."""
    frame = record.to_frame()
    if channel not in frame.columns:
        raise KeyError(f"channel {channel!r} missing from recording frame")
    return np.asarray(frame[channel], dtype=float)


def _basic_signal_sanity(x: np.ndarray, channel: str) -> None:
    """Shared assertions any realistic sensor trace must satisfy."""
    assert x.size > 0, f"{channel}: empty trace"
    assert np.isfinite(x).all(), f"{channel}: non-finite values present"
    # Temperature is the only channel with an explicit physical lower bound in the
    # MVP config; other channels are allowed to go slightly negative due to noise
    # around a non-zero mean (e.g. vibration could be AC-coupled in a future phase).
    if channel == "temperature":
        assert (x >= -40.0).all(), f"{channel}: below saturation floor"


class SensorDriftContract:
    """Reference "injector" implementing the F4 mechanism contract for tests.

    F4 is a *pure measurement artifact*: a slow monotone ramp/offset applied to the
    targeted channel only, parameterised by severity `s ∈ [0,1]`.

    This class is the **test baseline**, not a claim about the eventual production
    implementation. When `faults/drift.py` exists, replace usages of this class with
    the real injector and add integration-style checks.
    """

    @staticmethod
    def apply(record: SensorRecord, channel: str, severity: float, ramp: bool = True) -> SensorRecord:
        """Return a new SensorRecord with drift applied to one channel.

        Mechanism (F4):
        - Targeted channel only is modified.
        - drift magnitude scales with severity `s ∈ [0,1]`.
        - With `ramp=True` the drift is a monotone ramp across the sample
          (onset "gradual / incipient" per taxonomy §F4).
        - With `ramp=False` the drift is a constant offset from t=0 ("instantaneous").
        """
        if channel not in record.channels:
            raise ValueError(f"unknown drift target channel {channel!r}")
        if not (0.0 <= severity <= 1.0):
            raise ValueError(f"severity must be in [0,1], got {severity}")

        affected = np.asarray(record.channels[channel], dtype=float).copy()
        # Reference scale: a fraction of the healthy channel RMS so the drift is
        # measurable but never saturates the transducer in the MVP severity range.
        ref = float(np.sqrt(np.mean(affected**2)))
        ref = 1.0 if ref <= 0.0 or not math.isfinite(ref) else ref
        max_drift = 0.15 * ref  # 15% of RMS at s=1 — large enough to detect, small enough to stay in-range
        drift_mag = severity * max_drift

        if ramp:
            n = affected.size
            # monotone ramp from 0 at t=0 to drift_mag at the end of the sample
            t = np.linspace(0.0, 1.0, num=n, endpoint=True)
            affected = affected + drift_mag * t
        else:
            affected = affected + drift_mag

        channels = dict(record.channels)
        channels[channel] = affected
        meta = dict(record.meta)
        meta["drift_applied"] = {
            "channel": channel,
            "severity": float(severity),
            "ramp": bool(ramp),
            "max_drift": float(drift_mag),
        }
        return SensorRecord(
            channels=channels,
            fs=dict(record.fs),
            units=dict(record.units),
            meta=meta,
        )


DRIFT_SUT = SensorDriftContract  # replace with real injector once faults/drift.py exists


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("channel", ["speed", "torque", "current", "vibration"])
def test_drift_affects_only_targeted_channel(channel: str) -> None:
    """F4 contract: exactly the targeted channel changes; others are untouched."""
    healthy = _healthy_record(BASE_CONFIG, op_idx=1, seed=7)
    drifted = DRIFT_SUT.apply(healthy, channel=channel, severity=0.7, ramp=True)

    for ch in ["speed", "torque", "current", "vibration"]:
        h = _frame_for(healthy, ch)
        d = _frame_for(drifted, ch)
        if ch == channel:
            # Targeted channel must change somewhere (drift magnitude > 0 at s=0.7).
            diff = d - h
            assert np.isfinite(diff).all()
            assert float(np.max(np.abs(diff))) > 0.0
        else:
            # Non-targeted channels must be identical sample-for-sample (same RNG seed,
            # same measurement chain).
            np.testing.assert_array_equal(h, d, err_msg=f"{ch} must not change under {channel} drift")


def test_drift_temperature_is_wall_clock_monotone_ramp() -> None:
    """F4 'gradual' onset: drift on temperature increases monotonically across the sample."""
    healthy = _healthy_record(BASE_CONFIG, op_idx=1, seed=11)
    drifted = DRIFT_SUT.apply(healthy, channel="temperature", severity=0.8, ramp=True)
    temp = _frame_for(drifted, "temperature")
    healthy_temp = _frame_for(healthy, "temperature")
    drift = temp - healthy_temp
    assert drift.size > 2
    assert float(drift[0]) == pytest.approx(0.0, abs=1e-12)  # ramp starts at 0
    assert drift[-1] > drift[0]
    # Monotone non-decreasing (reference ramp implementation)
    assert (np.diff(drift) >= -1e-12).all()


def test_drift_instantaneous_offset_from_t0() -> None:
    """F4 'instantaneous' onset: constant offset present from the first sample."""
    healthy = _healthy_record(BASE_CONFIG, op_idx=1, seed=11)
    drifted = DRIFT_SUT.apply(healthy, channel="temperature", severity=0.6, ramp=False)
    drift = _frame_for(drifted, "temperature") - _frame_for(healthy, "temperature")
    assert drift.size > 0
    assert float(drift[0]) > 0.0
    assert np.allclose(drift, drift[0], atol=1e-12)


@pytest.mark.parametrize("severity", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_drift_magnitude_scales_with_severity(severity: float) -> None:
    """F4: drift magnitude is monotonic in severity s ∈ [0,1]."""
    healthy = _healthy_record(BASE_CONFIG, op_idx=1, seed=21)
    d_lo = DRIFT_SUT.apply(healthy, channel="current", severity=severity, ramp=True)
    d_hi = DRIFT_SUT.apply(healthy, channel="current", severity=min(severity + 0.1, 1.0), ramp=True)
    lo = _frame_for(d_lo, "current") - _frame_for(healthy, "current")
    hi = _frame_for(d_hi, "current") - _frame_for(healthy, "current")
    # Maximum absolute drift must not decrease when severity increases.
    assert float(np.max(np.abs(hi))) >= float(np.max(np.abs(lo))) - 1e-12


def test_drift_zero_severity_is_identical_to_healthy() -> None:
    """F4: s=0 means no active fault (healthy behaviour)."""
    healthy = _healthy_record(BASE_CONFIG, op_idx=1, seed=31)
    drifted = DRIFT_SUT.apply(healthy, channel="vibration", severity=0.0, ramp=True)
    np.testing.assert_array_equal(
        _frame_for(healthy, "vibration"),
        _frame_for(drifted, "vibration"),
        err_msg="s=0 drift must equal healthy recording",
    )


def test_drift_still_returns_valid_physical_ranges() -> None:
    """F4: injected drift must not violate transducer saturation bounds in the MVP range."""
    healthy = _healthy_record(BASE_CONFIG, op_idx=1, seed=41)
    for channel in ["speed", "torque", "current", "temperature", "vibration"]:
        drifted = DRIFT_SUT.apply(healthy, channel=channel, severity=1.0, ramp=True)
        spec = BASE_CONFIG["sensors"][channel]
        x = _frame_for(drifted, channel)
        if spec.get("min") is not None:
            assert (x >= spec["min"]).all(), f"{channel}: drift pushed values below min"
        if spec.get("max") is not None:
            assert (x <= spec["max"]).all(), f"{channel}: drift pushed values above max"


def test_drift_record_kept_valid_after_injection() -> None:
    """Post-injection record must still pass basic sensor-record sanity (no NaN/Inf, etc.)."""
    healthy = _healthy_record(BASE_CONFIG, op_idx=1, seed=51)
    for channel in ["speed", "torque", "current", "temperature", "vibration"]:
        drifted = DRIFT_SUT.apply(healthy, channel=channel, severity=0.9, ramp=True)
        for ch in ["speed", "torque", "current", "temperature", "vibration"]:
            _basic_signal_sanity(_frame_for(drifted, ch), ch)


def test_drift_reproducible_given_same_seed_and_params() -> None:
    """F4 parameter traceability: same config + seed ⇒ identical drifted recordings."""
    base = dict(BASE_CONFIG)
    r1 = DRIFT_SUT.apply(_healthy_record(base, op_idx=1, seed=61), channel="torque", severity=0.5, ramp=True)
    r2 = DRIFT_SUT.apply(_healthy_record(base, op_idx=1, seed=61), channel="torque", severity=0.5, ramp=True)
    for channel in ["speed", "torque", "current", "temperature", "vibration"]:
        np.testing.assert_array_equal(
            _frame_for(r1, channel),
            _frame_for(r2, channel),
            err_msg=f"drift not reproducible for {channel}",
        )


def test_sensor_drift_model_accepts_dict_times() -> None:
    """Regression: SensorDriftModel.apply must accept a per-channel *dict* of time
    grids (the type returned by DynamicsModel.generate) without KeyError."""
    from faults import SensorDriftModel

    machine = MachineModel(BASE_CONFIG["machine"])
    sensors = SensorModel(BASE_CONFIG["sensors"], seed=42)
    dynamics = DynamicsModel(machine, BASE_CONFIG["dynamics"], sensor_fs=sensors.fs)
    op = BASE_CONFIG["machine"]["operating_points"][1]
    eq = machine.equilibrium(float(op["rpm"]), float(op["load_nm"]))
    clean, times = dynamics.generate(eq, float(BASE_CONFIG["duration_s"]), seed=42)

    # ``times`` is a dict {channel: array} — the exact type the demo passes.
    assert isinstance(times, dict)

    model = SensorDriftModel(params={"channel": "temperature", "family": "linear_ramp",
                                     "severity": 0.6, "sign": 1.0})
    out, meta = model.apply(clean, times, eq, params=None,
                            duration_s=float(BASE_CONFIG["duration_s"]), seed=42)

    assert meta.fault_id == "F4"
    # Targeted channel must be modified; others untouched.
    assert not np.allclose(out["temperature"], np.asarray(clean["temperature"], dtype=float))
    for other in ("speed", "torque", "current", "vibration"):
        np.testing.assert_array_equal(
            np.asarray(clean[other], dtype=float), out[other],
            err_msg=f"channel {other} must be unchanged by F4 drift",
        )
