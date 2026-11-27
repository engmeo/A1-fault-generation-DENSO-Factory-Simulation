
#!/usr/bin/env python
# SPDX-License-Identifier: MIT
r"""A1 — F4 sensor-drift demonstration (Phase 2).

Generates one healthy recording plus two representative F4 sensor-drift
recordings (speed drift, temperature drift), saves wide CSVs under data/ and a
comparison plot under results/.

The demo uses the real :class:`faults.SensorDriftModel` API and the existing
simulator stack. It is a *measurement-chain* fault (docs/fault_taxonomy.md §F4,
assumption B.7): only the targeted channel changes relative to the healthy
reference; the machine physics is bit-identical.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from faults import SensorDriftModel
from simulator.machine import MachineModel
from simulator.dynamics import DynamicsModel
from simulator.sensors import SensorRecord, SensorModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Config shim — mirrors configs/mvp.yaml for the pieces used by this demo.
# ---------------------------------------------------------------------------
CONFIG: dict = {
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
        "operating_points": [
            {"rpm": 1200, "load_nm": 10.0},
            {"rpm": 1450, "load_nm": 12.0},
        ],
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

# ---------------------------------------------------------------------------
# Healthy / faulted recorder helpers
# ---------------------------------------------------------------------------


def _make_recording(op_idx: int = 1, seed: int = 42):
    machine = MachineModel(CONFIG["machine"])
    sensors = SensorModel(CONFIG["sensors"], seed=seed)
    dynamics = DynamicsModel(machine, CONFIG["dynamics"], sensor_fs=sensors.fs)
    op = CONFIG["machine"]["operating_points"][op_idx]
    eq = machine.equilibrium(float(op["rpm"]), float(op["load_nm"]))
    clean, times = dynamics.generate(eq, float(CONFIG["duration_s"]), seed=seed)
    return machine, sensors, dynamics, eq, clean, times, op


def build_healthy_frame(op_idx: int = 1, seed: int = 42) -> pd.DataFrame:
    _, sensors, _, eq, clean, _, op = _make_recording(op_idx=op_idx, seed=seed)
    record: SensorRecord = sensors.measure(clean, duration_s=float(CONFIG["duration_s"]))
    frame = record.to_frame(
        operating_point=f"op{op_idx}_rpm{int(op['rpm'])}_load{int(op['load_nm'])}"
    )
    return frame


def build_faulted_frame(
    channel: str,
    severity: float = 0.6,
    family: str = "linear_ramp",
    seed: int = 42,
    op_idx: int = 1,
) -> tuple[pd.DataFrame, dict]:
    model = SensorDriftModel(
        params={
            "channel": channel,
            "family": family,
            "severity": severity,
            "onset": "instantaneous",
            "sign": 1.0,
        }
    )
    _, sensors, _, eq, clean, times, op = _make_recording(op_idx=op_idx, seed=seed)
    faulted_clean, meta = model.apply(
        clean,
        times,
        eq,
        params=None,
        duration_s=float(CONFIG["duration_s"]),
        seed=seed,
        machine=None,
    )
    measured: SensorRecord = sensors.measure(
        faulted_clean, duration_s=float(CONFIG["duration_s"])
    )
    frame = measured.to_frame(
        operating_point=f"op{op_idx}_rpm{int(op['rpm'])}_load{int(op['load_nm'])}"
    )
    return frame, meta


def main() -> None:
    print("Generating healthy baseline ...")
    healthy = build_healthy_frame(op_idx=1, seed=42)

    print("Applying speed drift (linear ramp, s=0.6) ...")
    speed_frame, speed_meta = build_faulted_frame(
        channel="speed", severity=0.6, family="linear_ramp", seed=42, op_idx=1
    )

    print("Applying temperature drift (linear ramp, s=0.6) ...")
    temp_frame, temp_meta = build_faulted_frame(
        channel="temperature", severity=0.6, family="linear_ramp", seed=42, op_idx=1
    )

    # Save wide CSVs under data/
    healthy_path = DATA_DIR / "healthy_sensor_drift_demo.csv"
    speed_path = DATA_DIR / "speed_drift_sensor_drift_demo.csv"
    temp_path = DATA_DIR / "temperature_drift_sensor_drift_demo.csv"
    healthy.to_csv(healthy_path, index=False)
    speed_frame.to_csv(speed_path, index=False)
    temp_frame.to_csv(temp_path, index=False)
    print(f"Wrote CSV: {healthy_path}")
    print(f"Wrote CSV: {speed_path}")
    print(f"Wrote CSV: {temp_path}")

    # Save comparison plot under results/
    plot_path = RESULTS_DIR / "sensor_drift_comparison.png"
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    t = healthy["timestamp"].to_numpy()

    ax = axes[0]
    ax.plot(t, healthy["speed"].to_numpy(), label="healthy", linewidth=1.0)
    ax.plot(t, speed_frame["speed"].to_numpy(), label="speed drift (s=0.6, ramp)",
            linewidth=1.0, alpha=0.9)
    ax.set_ylabel("speed (rpm)")
    ax.set_title("F4 sensor drift — speed channel (measurement artifact, other channels unchanged)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(t, healthy["temperature"].to_numpy(), label="healthy", linewidth=1.0)
    ax.plot(t, temp_frame["temperature"].to_numpy(), label="temperature drift (s=0.6, ramp)",
            linewidth=1.0, alpha=0.9)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("temperature (degC)")
    ax.set_title("F4 sensor drift — temperature channel (measurement artifact, other channels unchanged)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Wrote PNG: {plot_path}")

    # Structured drift summary vs healthy measurements
    print("\n=== Structured drift relative to healthy measurements ===")
    for name, frame, meta in [
        ("speed drift", speed_frame, speed_meta),
        ("temperature drift", temp_frame, temp_meta),
    ]:
        channel = meta.params["channel"]
        healthy_rms = float(np.sqrt(np.mean(healthy[channel].to_numpy() ** 2)))
        drifted_rms = float(np.sqrt(np.mean(frame[channel].to_numpy() ** 2)))
        diff = frame[channel].to_numpy() - healthy[channel].to_numpy()
        print(f"\n* {name}:")
        print(f"  targeted channel    : {channel}")
        print(f"  family              : {meta.params['family']}")
        print(f"  severity            : {meta.params['severity']}")
        print(f"  onset               : {meta.params['onset']}")
        print(f"  sign                : {meta.params['sign']}")
        print(f"  healthy RMS         : {healthy_rms:.6g}")
        print(f"  drifted RMS         : {drifted_rms:.6g}")
        print(f"  RMS delta           : {drifted_rms - healthy_rms:+.6g}")
        print(f"  max abs drift       : {float(np.max(np.abs(diff))):+.6g}")
        print(f"  mean drift          : {float(np.mean(diff)):+.6g}")
        print(f"  affected channels   : {meta.affected_channels}")
        print(f"  other channels      : unchanged vs healthy (mechanism contract F4)")

    print("\nDemo completed successfully.")
    print(f"CSVs: {healthy_path}, {speed_path}, {temp_path}")
    print(f"PNG : {plot_path}")


if __name__ == "__main__":
    main()


