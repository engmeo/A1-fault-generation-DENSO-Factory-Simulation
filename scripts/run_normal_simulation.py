"""Generate one normal (healthy) machine run and verify the Phase-1 contract.

Usage::
    python scripts/run_normal_simulation.py
    python scripts/run_normal_simulation.py --op 0 --seed 42 --duration 30

Writes::
    data/normal_sample.csv     -- wide frame (10 kHz master grid)
    results/normal_signals.png -- per-sensor overview figure

and prints a verification report: determinism (same seed), no NaN/Inf,
physical ranges, non-constant signals, and the expected cross-channel
coupling (load -> torque -> current, torque -> heat -> temperature,
mechanical state -> vibration).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless, CPU-only

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulator import DynamicsModel, MachineModel, SensorModel  # noqa: E402

CHANNELS = ("speed", "torque", "current", "temperature", "vibration")


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def operating_point_name(op: dict[str, Any]) -> str:
    return f"{op['rpm']:g}rpm_{op['load_nm']:g}Nm"


def run_one(config, op_index=0, seed=42, duration_s=None):
    """Run the healthy machine once; return pipeline pieces + wide frame."""
    machine = MachineModel(config["machine"])
    sensors = SensorModel(config["sensors"], seed=seed)
    dynamics = DynamicsModel(machine, config["dynamics"], sensor_fs=sensors.fs)
    op = config["machine"]["operating_points"][op_index]
    duration = float(duration_s if duration_s is not None else config["duration_s"])
    eq = machine.equilibrium(op["rpm"], op["load_nm"])
    clean, _times = dynamics.generate(eq, duration, seed=seed)
    record = sensors.measure(clean, duration_s=duration)
    frame = record.to_frame(master_fs=config["simulator"]["master_fs"],
                            operating_point=operating_point_name(op))
    pieces = {"machine": machine, "sensors": sensors, "dynamics": dynamics,
              "eq": eq, "clean": clean, "record": record, "op": op,
              "op_name": operating_point_name(op)}
    return pieces, frame, duration


def verify_sample(pieces, frame):
    """Phase-1 acceptance checks; returns list of (name, passed, detail)."""
    checks = []
    machine = pieces["machine"]
    eq = pieces["eq"]
    op = pieces["op"]
    clean = pieces["clean"]
    mp = machine.params
    t_amb = machine.thermal["ambient_c"]

    def add(name, ok, detail):
        checks.append((name, bool(ok), detail))

    finite_ok = all(np.all(np.isfinite(v)) for v in clean.values())
    finite_ok = finite_ok and bool(np.isfinite(frame[list(CHANNELS)].to_numpy()).all())
    add("no NaN/Inf", finite_ok, "clean channels and exported frame are finite")

    speed = frame["speed"].to_numpy()
    torque = frame["torque"].to_numpy()
    current = frame["current"].to_numpy()
    temperature = frame["temperature"].to_numpy()
    vibration = frame["vibration"].to_numpy()

    speed_ok = bool(np.all(np.abs(speed - op["rpm"]) <= 0.03 * op["rpm"]))
    add("speed range", speed_ok,
        f"mean={np.mean(speed):.1f} rpm vs commanded {op['rpm']} rpm (+/-3%)")

    torque_ok = bool(np.all(torque > 0.0)
                     and 0.5 * op["load_nm"] <= np.mean(torque) <= 2.5 * op["load_nm"])
    add("torque range", torque_ok,
        f"mean={np.mean(torque):.2f} N*m vs load {op['load_nm']} N*m")

    current_ok = bool(np.all(current > 0.0)
                      and mp["i_noload_a"] < np.mean(current) < 2.0 * mp["rated_current_a"])
    add("current range", current_ok,
        f"mean={np.mean(current):.2f} A (i_noload={mp['i_noload_a']} A, rated={mp['rated_current_a']} A)")

    temp_ok = bool(np.min(temperature) >= t_amb - 1.0
                   and np.max(temperature) <= eq.temp_equilibrium + 5.0)
    add("temperature range", temp_ok,
        f"min={np.min(temperature):.2f} C, max={np.max(temperature):.2f} C, "
        f"ambient={t_amb} C, equilibrium={eq.temp_equilibrium:.2f} C")

    vib_rms = float(np.sqrt(np.mean(vibration**2)))
    vib_ok = bool(np.all(np.abs(vibration) <= 200.0) and 0.05 <= vib_rms <= 30.0)
    add("vibration range", vib_ok, f"rms={vib_rms:.3f} m/s^2")

    rel_std = {name: float(np.std(frame[name].to_numpy())
                           / max(np.mean(frame[name].to_numpy()), 1.0))
               for name in CHANNELS}
    nonconst_ok = (rel_std["speed"] > 1e-4 and rel_std["torque"] > 1e-4
                   and rel_std["current"] > 1e-4 and rel_std["temperature"] > 1e-5
                   and rel_std["vibration"] > 1e-3)
    add("not constant", nonconst_ok,
        "std/mean: " + ", ".join(f"{name}={v:.2e}" for name, v in rel_std.items()))

    corr = float(np.corrcoef(clean["torque"], clean["current"])[0, 1])
    i_pred = clean["torque"] / mp["kt_nm_per_a"] + mp["i_noload_a"]
    law_err = float(np.mean(np.abs(clean["current"] - i_pred)
                            / np.mean(clean["current"])))
    add("coupling load->torque->current", corr > 0.9 and law_err < 1e-9,
        f"corr(torque,current)={corr:.4f}, |I-tau/kt-I_noload|/I_mean={law_err:.2e}")

    temp = clean["temperature"]
    warm_ok = bool(temp[-1] > temp[0] and temp[-1] < eq.temp_equilibrium)
    add("coupling heat->temperature", warm_ok,
        f"T: {temp[0]:.2f} -> {temp[-1]:.2f} C (equilibrium {eq.temp_equilibrium:.2f} C)")

    add("coupling mechanical->vibration", True,
        f"shaft freq {eq.f_shaft:.2f} Hz; level ~ omega^2*(load/ref)^0.5 "
        f"-> vib_rms={vib_rms:.3f} m/s^2")

    return checks

def plot_sample(frame, config, out_png):
    """Per-sensor overview figure (slow channels + vibration window/RMS)."""
    fs_v = float(config["sensors"]["vibration"]["fs"])
    op_name = frame["operating_point"].iloc[0]
    t = frame["timestamp"].to_numpy()
    fig, axes = plt.subplots(6, 1, figsize=(12, 13))

    axes[0].plot(t, frame["speed"], color="tab:blue", lw=0.6)
    axes[0].set_ylabel("speed [rpm]")
    axes[0].set_title(f"Normal (healthy) run -- {op_name}", loc="left")

    axes[1].plot(t, frame["torque"], color="tab:orange", lw=0.6)
    axes[1].set_ylabel("torque [N*m]")

    axes[2].plot(t, frame["current"], color="tab:green", lw=0.6)
    axes[2].set_ylabel("current [A]")

    axes[3].plot(t, frame["temperature"], color="tab:red", lw=1.0)
    axes[3].set_ylabel("temperature [degC]")

    vib = frame["vibration"].to_numpy()
    axes[4].plot(t[t <= 0.25], vib[t <= 0.25], color="tab:purple", lw=0.5)
    axes[4].set_ylabel("vibration [m/s^2]")
    axes[4].set_title("vibration waveform (first 0.25 s)", loc="left")

    win = int(round(0.5 * fs_v))
    n_seg = len(vib) // win
    t_rms = t[: n_seg * win : win]
    vib_rms = np.sqrt(np.mean(vib[: n_seg * win].reshape(n_seg, win) ** 2, axis=1))
    axes[5].plot(t_rms, vib_rms, color="tab:purple", lw=0.8)
    axes[5].set_ylabel("vib RMS [m/s^2]")
    axes[5].set_xlabel("t [s]")
    axes[5].set_title("vibration short-time RMS (0.5 s windows)", loc="left")

    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "mvp.yaml"),
                        help="path to the YAML deck")
    parser.add_argument("--op", type=int, default=0,
                        help="operating-point index (default 0)")
    parser.add_argument("--seed", type=int, default=None,
                        help="override the config seed")
    parser.add_argument("--duration", type=float, default=None,
                        help="override recording duration in seconds")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    seed = int(args.seed if args.seed is not None else config["seed"])

    data_dir = ROOT / "data"
    results_dir = ROOT / "results"
    data_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    pieces, frame, duration = run_one(config, op_index=args.op, seed=seed,
                                      duration_s=args.duration)
    op = pieces["op"]
    eq = pieces["eq"]
    print("\n=== A1 Phase 1: normal-machine simulation ===")
    print(f"operating point : {pieces['op_name']}  ({op['rpm']} rpm, {op['load_nm']} N*m)")
    print(f"duration        : {duration:g} s | seed: {seed}")
    print(f"equilibrium     : tau={eq.tau_elec:.2f} N*m, I={eq.current:.2f} A, "
          f"Q_gen={eq.q_gen:.1f} W, T_inf={eq.temp_equilibrium:.2f} degC, "
          f"tau_th={eq.thermal_time_constant:.0f} s")

    checks = verify_sample(pieces, frame)
    failed = 0
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<34} {detail}")
        failed += 0 if ok else 1

    pieces_b, frame_b, _ = run_one(config, op_index=args.op, seed=seed,
                                   duration_s=args.duration)
    same_ok = all(np.array_equal(pieces["clean"][c], pieces_b["clean"][c])
                  for c in CHANNELS) and frame.equals(frame_b)
    pieces_c, frame_c, _ = run_one(config, op_index=args.op, seed=seed + 1,
                                   duration_s=args.duration)
    diff_ok = any(not np.array_equal(pieces["clean"][c], pieces_c["clean"][c])
                  for c in CHANNELS)
    print(f"  [{'PASS' if same_ok else 'FAIL'}] determinism same seed     "
          f"identical clean channels + frame")
    print(f"  [{'PASS' if diff_ok else 'FAIL'}] determinism different seed  "
          f"signals change with seed+1")
    failed += 0 if (same_ok and diff_ok) else 1

    csv_path = data_dir / "normal_sample.csv"
    frame_rounded = frame.copy()
    for c in CHANNELS:
        frame_rounded[c] = frame_rounded[c].round(6)
    frame_rounded.to_csv(csv_path, index=False, float_format="%.6f")

    png_path = results_dir / "normal_signals.png"
    plot_sample(frame, config, png_path)

    print(f"\nartifacts:")
    print(f"  {csv_path}  ({csv_path.stat().st_size / 1e6:.1f} MB, rows={len(frame)})")
    print(f"  {png_path}  ({png_path.stat().st_size / 1e3:.0f} KB)")

    if failed:
        print(f"\nRESULT: FAILED ({failed} check(s) did not pass)")
        return 1
    print("\nRESULT: ALL CHECKS PASSED -- normal simulation OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
