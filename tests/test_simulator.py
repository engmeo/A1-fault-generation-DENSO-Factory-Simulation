"""Lightweight Phase-1 tests for the normal-machine simulator.

Covers the Phase-1 contract:
  * equilibrium physics (docs/assumptions.md A.1-A.3),
  * the wide DataFrame schema (timestamp | speed | torque | current |
    temperature | vibration | operating_point),
  * deterministic output for the same seed,
  * no NaN/Inf and sensible physical ranges,
  * non-constant signals,
  * the required channel coupling: load -> torque -> current,
    torque -> heat -> temperature, mechanical state -> vibration.

Run from the repository root with ``python -m pytest tests -q``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulator import (  # noqa: E402
    CHANNELS,
    DynamicsModel,
    MachineModel,
    SensorModel,
    add_awgn,
    child_rng,
    quantize_signal,
    saturate_signal,
)

CONFIG_PATH = ROOT / "configs" / "mvp.yaml"
EXPECTED_COLUMNS = ["timestamp", "speed", "torque", "current", "temperature",
                    "vibration", "operating_point"]


@pytest.fixture(scope="session")
def config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build(config: dict, op: dict | None = None, duration_s: float = 6.0,
          seed: int = 42) -> dict:
    """Run the full healthy pipeline for one operating point."""
    machine = MachineModel(config["machine"])
    sensors = SensorModel(config["sensors"], seed=seed)
    dynamics = DynamicsModel(machine, config["dynamics"], sensor_fs=sensors.fs)
    if op is None:
        op = config["machine"]["operating_points"][0]
    eq = machine.equilibrium(op["rpm"], op["load_nm"])
    clean, times = dynamics.generate(eq, duration_s, seed=seed)
    record = sensors.measure(clean, duration_s=duration_s)
    frame = record.to_frame(master_fs=config["simulator"]["master_fs"],
                            operating_point=f"{op['rpm']:g}rpm_{op['load_nm']:g}Nm")
    return {"machine": machine, "sensors": sensors, "dynamics": dynamics,
            "eq": eq, "clean": clean, "times": times, "record": record,
            "frame": frame, "op": op}


# ===========================================================================
# 1. Equilibrium physics  (docs/assumptions.md A.1, A.2, A.3)
# ===========================================================================

def test_equilibrium_torque_balance(config) -> None:
    """A.2: quasi-steady motor torque = load + friction + coupling loss."""
    machine = MachineModel(config["machine"])
    eq = machine.equilibrium(1450.0, 12.0)
    w = MachineModel.omega(1450.0)
    w_rated = MachineModel.omega(config["machine"]["rated_speed_rpm"])
    mp = machine.params
    friction = mp["b_viscous_nms_per_rad"] * w + mp["tau_coulomb_nm"]
    extra = mp["coup_loss_coeff"] * (w / w_rated) ** 2 * 12.0
    assert eq.tau_elec == pytest.approx(12.0 + friction + extra, rel=1e-9)


def test_equilibrium_current_law(config) -> None:
    """A.1: I = tau_elec / kt + I_noload."""
    machine = MachineModel(config["machine"])
    eq = machine.equilibrium(1450.0, 12.0)
    expected = (eq.tau_elec / machine.params["kt_nm_per_a"]
                + machine.params["i_noload_a"])
    assert eq.current == pytest.approx(expected, rel=1e-9)


def test_equilibrium_thermal_law(config) -> None:
    """A.3: T_inf = T_amb + Q_gen/(hA);  tau_th = C/(hA)."""
    machine = MachineModel(config["machine"])
    eq = machine.equilibrium(1450.0, 12.0)
    th = machine.thermal
    assert eq.temp_equilibrium == pytest.approx(
        th["ambient_c"] + eq.q_gen / th["hA_w_per_k"], rel=1e-9)
    assert eq.thermal_time_constant == pytest.approx(
        th["cap_j_per_k"] / th["hA_w_per_k"], rel=1e-9)
    assert eq.temp_equilibrium > th["ambient_c"]

# ===========================================================================
# 2. Wide frame contract
# ===========================================================================

def test_frame_columns_and_rows(config) -> None:
    item = build(config, duration_s=6.0, seed=42)
    frame = item["frame"]
    assert list(frame.columns) == EXPECTED_COLUMNS
    master_fs = max(spec["fs"] for spec in config["sensors"].values())
    assert len(frame) == round(6.0 * master_fs)
    assert frame["timestamp"].is_monotonic_increasing
    dt = frame["timestamp"].diff().dropna()
    assert float(dt.max()) == pytest.approx(1.0 / master_fs, rel=1e-6)
    assert float(dt.min()) == pytest.approx(1.0 / master_fs, rel=1e-6)
    assert (frame["operating_point"].astype(str).str.len() > 0).all()


def test_frame_stepheld_slow_channels(config) -> None:
    """Temperature step-holds at 1 Hz -> a few distinct values on 10 kHz."""
    item = build(config, duration_s=6.0, seed=42)
    temp = item["frame"]["temperature"].to_numpy()
    n_changes = int(np.sum(np.diff(temp) != 0.0)) + 1
    assert n_changes == round(6.0 * config["sensors"]["temperature"]["fs"])


# ===========================================================================
# 3. Determinism
# ===========================================================================

def test_determinism_same_seed(config) -> None:
    a = build(config, duration_s=6.0, seed=42)
    b = build(config, duration_s=6.0, seed=42)
    for channel in CHANNELS:
        assert np.array_equal(a["clean"][channel], b["clean"][channel])
        assert np.array_equal(a["record"].channels[channel],
                              b["record"].channels[channel])
    assert a["frame"].equals(b["frame"])


def test_determinism_different_seed(config) -> None:
    a = build(config, duration_s=6.0, seed=42)
    b = build(config, duration_s=6.0, seed=43)
    assert any(not np.array_equal(a["clean"][c], b["clean"][c])
               for c in CHANNELS)
    assert not a["frame"].equals(b["frame"])


# ===========================================================================
# 4. No NaN/Inf and sensible ranges
# ===========================================================================

def test_no_nan_inf(config) -> None:
    item = build(config, duration_s=6.0, seed=42)
    for channel in CHANNELS:
        assert np.all(np.isfinite(item["clean"][channel]))
        assert np.all(np.isfinite(item["record"].channels[channel]))
    assert np.isfinite(item["frame"][list(CHANNELS)].to_numpy()).all()


def test_sensible_ranges(config) -> None:
    item = build(config, op=config["machine"]["operating_points"][1],
                 duration_s=6.0, seed=42)
    mp = item["machine"].params
    frame = item["frame"]
    op = item["op"]
    eq = item["eq"]

    speed = frame["speed"].to_numpy()
    torque = frame["torque"].to_numpy()
    current = frame["current"].to_numpy()
    temperature = frame["temperature"].to_numpy()
    vibration = frame["vibration"].to_numpy()

    assert np.all(np.abs(speed - op["rpm"]) <= 0.03 * op["rpm"])
    assert np.all(torque > 0.0)
    assert 0.5 * op["load_nm"] <= np.mean(torque) <= 2.5 * op["load_nm"]
    assert np.all(current > 0.0)
    assert mp["i_noload_a"] < np.mean(current) < 2.0 * mp["rated_current_a"]
    t_amb = item["machine"].thermal["ambient_c"]
    assert np.min(temperature) >= t_amb - 1.0
    assert np.max(temperature) <= eq.temp_equilibrium + 5.0
    assert np.all(np.abs(vibration) <= 200.0)
    assert 0.05 <= np.sqrt(np.mean(vibration**2)) <= 30.0


def test_signals_not_constant(config) -> None:
    item = build(config, duration_s=6.0, seed=42)
    frame = item["frame"]
    for channel in CHANNELS:
        assert np.std(frame[channel].to_numpy()) > 0.0
    assert np.std(frame["speed"].to_numpy()) / np.mean(frame["speed"].to_numpy()) > 1e-4
    assert np.std(frame["torque"].to_numpy()) / np.mean(frame["torque"].to_numpy()) > 1e-4
    assert np.std(frame["current"].to_numpy()) / np.mean(frame["current"].to_numpy()) > 1e-4
    assert np.std(frame["temperature"].to_numpy()) > 1e-5
    assert np.std(frame["vibration"].to_numpy()) > 1e-3


# ===========================================================================
# 5. Coupling  (the sensors must NOT be independent random variables)
# ===========================================================================

def test_coupling_current_torque(config) -> None:
    """A.1: current follows torque instantaneously (clean and measured)."""
    item = build(config, duration_s=6.0, seed=42)
    tau = item["clean"]["torque"]
    cur = item["clean"]["current"]
    expected = (tau / item["machine"].params["kt_nm_per_a"]
                + item["machine"].params["i_noload_a"])
    assert np.allclose(cur, expected, rtol=1e-9, atol=1e-9)
    tau_m = item["record"].channels["torque"]
    cur_m = item["record"].channels["current"]
    corr = np.corrcoef(tau_m, cur_m)[0, 1]
    assert corr > 0.8
    ac_tau = tau_m - np.mean(tau_m)
    ac_cur = cur_m - np.mean(cur_m)
    xcorr = np.correlate(ac_tau, ac_cur, mode="full")
    peak_lag = np.argmax(np.abs(xcorr)) - (len(ac_tau) - 1)
    assert abs(peak_lag) <= 1


def test_coupling_load_torque_current_levels(config) -> None:
    """Operating/load -> torque -> current: mean I rises with load."""
    lo = build(config, op={"rpm": 1450.0, "load_nm": 10.0},
               duration_s=6.0, seed=42)
    hi = build(config, op={"rpm": 1450.0, "load_nm": 12.0},
               duration_s=6.0, seed=42)
    delta_i = np.mean(hi["clean"]["current"]) - np.mean(lo["clean"]["current"])
    delta_load = hi["op"]["load_nm"] - lo["op"]["load_nm"]
    expected = delta_load / lo["machine"].params["kt_nm_per_a"]
    assert delta_i == pytest.approx(expected, rel=0.1)


def test_coupling_temperature_warmup(config) -> None:
    """A.3: torque/current heat -> first-order warm-up toward equilibrium."""
    item = build(config, duration_s=60.0, seed=42)
    temp = item["clean"]["temperature"]
    assert temp[-1] > temp[0]
    assert np.all(np.diff(temp) > 0.0)
    assert temp[-1] < item["eq"].temp_equilibrium


def test_coupling_load_heat_temperature(config) -> None:
    """More load -> more I^2*R heat -> higher equilibrium and end temperature."""
    lo = build(config, op={"rpm": 1200.0, "load_nm": 10.0},
               duration_s=60.0, seed=42)
    hi = build(config, op={"rpm": 1200.0, "load_nm": 12.0},
               duration_s=60.0, seed=42)
    assert hi["eq"].temp_equilibrium > lo["eq"].temp_equilibrium + 0.5
    assert hi["eq"].q_gen > lo["eq"].q_gen
    assert hi["clean"]["temperature"][-1] > lo["clean"]["temperature"][-1]


def test_coupling_vibration_speed_squared(config) -> None:
    """A.5: imbalance forcing ~ omega^2 -> vibration RMS scales with rpm^2."""
    lo = build(config, op={"rpm": 1200.0, "load_nm": 12.0},
               duration_s=6.0, seed=42)
    hi = build(config, op={"rpm": 1450.0, "load_nm": 12.0},
               duration_s=6.0, seed=42)
    rms_lo = float(np.sqrt(np.mean(lo["clean"]["vibration"] ** 2)))
    rms_hi = float(np.sqrt(np.mean(hi["clean"]["vibration"] ** 2)))
    expected = (1450.0 / 1200.0) ** 2
    assert rms_hi / rms_lo == pytest.approx(expected, rel=0.08)


def test_coupling_vibration_load(config) -> None:
    """Higher assembly load -> moderately higher vibration level (^0.5)."""
    lo = build(config, op={"rpm": 1450.0, "load_nm": 10.0},
               duration_s=6.0, seed=42)
    hi = build(config, op={"rpm": 1450.0, "load_nm": 12.0},
               duration_s=6.0, seed=42)
    rms_lo = float(np.sqrt(np.mean(lo["clean"]["vibration"] ** 2)))
    rms_hi = float(np.sqrt(np.mean(hi["clean"]["vibration"] ** 2)))
    expected = (12.0 / 10.0) ** 0.5
    assert rms_hi / rms_lo == pytest.approx(expected, rel=0.08)


def test_coupling_vibration_harmonics(config) -> None:
    """Vibration is shaft-locked: spectral peaks at k*shaft frequency."""
    item = build(config, duration_s=6.0, seed=42)
    fs_v = config["sensors"]["vibration"]["fs"]
    vib = item["clean"]["vibration"]
    f_shaft = item["eq"].f_shaft
    spec = np.abs(np.fft.rfft(vib - np.mean(vib)))
    freqs = np.fft.rfftfreq(len(vib), d=1.0 / fs_v)
    for k in (1, 2):
        target = k * f_shaft
        band = np.abs(freqs - target) <= 0.5
        assert np.any(band)
        peak_f = freqs[band][np.argmax(spec[band])]
        assert abs(peak_f - target) <= 0.5


# ===========================================================================
# 6. Unit pieces: noise, quantization, saturate, CSV round-trip
# ===========================================================================

def test_noise_awgn_seeded_additive() -> None:
    flat = np.full(2000, 10.0)
    y_a = add_awgn(flat, 40.0, child_rng(1, "test-noise"))
    y_b = add_awgn(flat, 40.0, child_rng(1, "test-noise"))
    assert np.array_equal(y_a, y_b)
    sigma = 10.0 / (10.0 ** (40.0 / 20.0))
    assert y_a.std() == pytest.approx(sigma, rel=0.2)
    assert abs(np.mean(y_a) - 10.0) < 0.05
    assert not np.array_equal(y_a, flat)


def test_quantize_and_saturate() -> None:
    sig = np.linspace(0.0, 10.0, 1000)
    q = quantize_signal(sig, 3)
    assert len(np.unique(np.round(q, 6))) <= 8
    sat = saturate_signal(sig, lo=2.0, hi=8.0)
    assert sat.min() == 2.0 and sat.max() == 8.0


def test_csv_roundtrip(tmp_path) -> None:
    with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    item = build(cfg, duration_s=2.0, seed=42)
    path = tmp_path / "normal_sample.csv"
    item["frame"].to_csv(path, index=False, float_format="%.6f")
    back = pd.read_csv(path)
    assert list(back.columns) == EXPECTED_COLUMNS
    assert len(back) == len(item["frame"])
    for col in ("speed", "torque", "current", "temperature", "vibration"):
        assert np.allclose(back[col].to_numpy(),
                           item["frame"][col].to_numpy(), rtol=1e-5, atol=1e-5)
