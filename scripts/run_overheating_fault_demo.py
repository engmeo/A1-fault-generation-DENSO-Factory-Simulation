"""Phase 2C demo -- F3 overheating / cooling degradation.

Usage::
    python scripts/run_overheating_fault_demo.py
    python scripts/run_overheating_fault_demo.py --severity 0.9 --duration 600

Runs the healthy machine and injects the F3 mechanism (degraded cooling
conductance eta_cool in the lumped thermal balance, docs/fault_taxonomy.md
section F3) at a moderate and a severe level, then verifies the contract:

  * severity 0 reproduces the healthy signals exactly,
  * same seed -> bit-identical; the thermal mechanism is fully deterministic,
  * steady state shifts up: T_inf = T_amb + (Q_gen + dQ)/(eta_cool*hA),
  * transient slows: tau' = C/(eta_cool*hA) > tau_th (slower cooling),
  * weak current penalty; torque and speed unchanged,
  * the perturbation is a smooth monotone first-order response (no noise).

Writes::
    data/overheating_healthy_sample.csv    (10 Hz master grid)
    data/overheating_moderate_sample.csv
    data/overheating_severe_sample.csv
    results/overheating_fault_demo.png     (comparison figure)
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless, CPU-only

import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from faults import OverheatingModel  # noqa: E402
from simulator import DynamicsModel, MachineModel, SensorModel  # noqa: E402

CHANNELS = ("speed", "torque", "current", "temperature", "vibration")
MASTER_FS = 10.0          # demo CSV rate (thermal-dominated mechanism)


def build_clean(config, seed, duration_s=None):
    machine = MachineModel(config["machine"])
    sensors = SensorModel(config["sensors"], seed=seed)
    dynamics = DynamicsModel(machine, config["dynamics"], sensor_fs=sensors.fs)
    op = config["machine"]["operating_points"][0]
    duration = float(duration_s if duration_s is not None
                     else config["duration_s"])
    eq = machine.equilibrium(op["rpm"], op["load_nm"])
    clean, times = dynamics.generate(eq, duration, seed=seed)
    return {"machine": machine, "sensors": sensors, "eq": eq, "op": op,
            "clean": clean, "times": times, "duration_s": duration}


def verify(item, model, severity):
    """Mechanism contract checks for one severity; returns results dict."""
    clean, eq = item["clean"], item["eq"]
    duration = item["duration_s"]
    prm = {"severity": severity, "onset_time_s": 0.0}
    faulted, meta = model.apply(clean, item["times"], eq, prm, duration,
                                item["seed"], item["machine"])
    faulted_again, _ = model.apply(clean, item["times"], eq, prm, duration,
                                   item["seed"], item["machine"])
    healthy0, _ = model.apply(clean, item["times"], eq, {"severity": 0.0},
                              duration, item["seed"], item["machine"])

    checks = []

    def add(name, ok, detail):
        checks.append((name, bool(ok), detail))

    add("determinism (same seed)",
        all(np.array_equal(faulted[c], faulted_again[c]) for c in CHANNELS),
        "bit-identical clean channels")
    add("severity 0 == healthy",
        all(np.array_equal(healthy0[c], clean[c]) for c in CHANNELS),
        "mechanism off -> exact healthy copy")
    add("no NaN/Inf", all(np.all(np.isfinite(v)) for v in faulted.values()),
        "faulted channels finite")

    d_obs = faulted["temperature"][-1] - clean["temperature"][-1]
    add("steady state shifts up", d_obs > 0.0,
        f"dT(600s)={d_obs:+.2f} K vs analytic dT_inf="
        f"{meta.defect['delta_t_steady_state_k']:+.2f} K")
    add("dT_inf matches thermal balance",
        math.isclose(meta.defect["delta_t_steady_state_k"],
                     meta.defect["t_inf_faulted_c"]
                     - meta.defect["t_inf_healthy_c"], rel_tol=1e-9),
        f"T_inf {meta.defect['t_inf_healthy_c']:.2f} -> "
        f"{meta.defect['t_inf_faulted_c']:.2f} degC")
    add("cooling time constant slows",
        meta.defect["tau_th_effective_s"] > meta.defect["tau_th_healthy_s"],
        f"tau_th {meta.defect['tau_th_healthy_s']:.0f} s -> "
        f"{meta.defect['tau_th_effective_s']:.0f} s "
        f"(eta_cool={meta.defect['eta_cool_effective']:.2f})")

    d1 = np.diff(faulted["temperature"] - clean["temperature"])
    d2 = np.diff(faulted["temperature"] - clean["temperature"], n=2)
    add("first-order response (not noise)",
        bool(np.all(d1 >= -1e-12)) and float(np.abs(d2).max()) < 1e-2,
        f"monotone, max|d2T|={float(np.abs(d2).max()):.1e} K")

    d_i = faulted["current"][-1] - clean["current"][-1]
    add("weak current penalty only",
        0.0 <= d_i < 0.05 * eq.current and np.array_equal(
            faulted["torque"], clean["torque"]) and np.array_equal(
            faulted["speed"], clean["speed"]),
        f"dI={d_i:+.3f} A, torque/speed bit-identical")

    return {"faulted": faulted, "meta": meta, "checks": checks,
            "d_final": float(d_obs)}


def plot_demo(item, runs, out_png):
    """runs: dict severity -> (faulted, meta)."""
    clean = item["clean"]
    t_th = np.arange(len(clean["temperature"])) / 1.0
    fig, axes = plt.subplots(3, 2, figsize=(13, 9))

    for s, (faulted, meta) in runs.items():
        label = "healthy" if s == 0.0 else f"F3 s={s:g}"
        axes[0, 0].plot(t_th, faulted["temperature"], lw=1.1, label=label)
        if s > 0:
            axes[0, 0].axhline(meta.defect["t_inf_faulted_c"], ls=":",
                               lw=0.8, color="gray")
    axes[0, 0].set_title("temperature: healthy vs moderate vs severe "
                         "(dotted: analytic T_inf)")
    axes[0, 0].legend(fontsize=8)

    for s, (faulted, meta) in runs.items():
        if s == 0.0:
            continue
        axes[0, 1].plot(t_th, faulted["temperature"] - clean["temperature"],
                        lw=1.1, label=f"deltaT s={s:g}")
        tau = meta.defect["tau_th_effective_s"]
        src = meta.defect["delta_t_steady_state_k"]
        # constant-source approximation of the perturbation response
        pred = src * (1.0 - np.exp(-t_th / tau))
        axes[0, 1].plot(t_th, pred, ls="--", lw=0.9)
    axes[0, 1].set_title("perturbation deltaT and first-order prediction")
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].plot(np.arange(len(clean["torque"])) / 100.0, clean["torque"],
                    lw=0.7, label="healthy")
    axes[1, 0].plot(np.arange(len(clean["torque"])) / 100.0,
                    runs[0.9][0]["torque"], lw=0.7, label="F3 s=0.9")
    axes[1, 0].set_title("torque (unchanged by F3)")
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].plot(np.arange(len(clean["current"])) / 100.0,
                    clean["current"], lw=0.7, label="healthy")
    axes[1, 1].plot(np.arange(len(clean["current"])) / 100.0,
                    runs[0.9][0]["current"], lw=0.7, label="F3 s=0.9")
    axes[1, 1].set_title("current (weak winding-efficiency penalty)")
    axes[1, 1].legend(fontsize=8)

    sevs = sorted(s for s in runs if s > 0.0)
    finals = [runs[s][0]["temperature"][-1] - clean["temperature"][-1]
              for s in sevs]
    tau_eff = [runs[s][1].defect["tau_th_effective_s"] for s in sevs]
    axes[2, 0].plot(sevs, finals, "o-", label="dT(600 s) observed")
    axes[2, 0].plot(sevs, [runs[s][1].defect["delta_t_steady_state_k"]
                           for s in sevs], "s--", label="dT_inf analytic")
    axes[2, 0].set_xlabel("severity")
    axes[2, 0].set_title("thermal manifestation vs severity")
    axes[2, 0].legend(fontsize=8)

    axes[2, 1].plot(sevs, tau_eff, "o-")
    axes[2, 1].axhline(runs[sevs[0]][1].defect["tau_th_healthy_s"], ls="--",
                       color="gray", label="healthy tau_th")
    axes[2, 1].set_xlabel("severity")
    axes[2, 1].set_title("effective cooling time constant tau' = C/(eta*hA)")
    axes[2, 1].legend(fontsize=8)

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1], axes[2, 0],
               axes[2, 1]):
        ax.set_xlabel("t [s]" if ax not in (axes[2, 0], axes[2, 1])
                      else "severity")
    fig.suptitle("F3 overheating / cooling degradation -- mechanism check",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "mvp.yaml"))
    parser.add_argument("--severity", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--duration", type=float, default=600.0)
    args = parser.parse_args(argv)

    with open(args.config, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    seed = int(args.seed if args.seed is not None else config["seed"])

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    item = build_clean(config, seed, duration_s=args.duration)
    item["seed"] = seed
    duration = item["duration_s"]

    print("\n=== A1 Phase 2C: F3 overheating / cooling-degradation demo ===")
    print(f"operating point : {item['op']['rpm']:g} rpm, "
          f"{item['op']['load_nm']:g} N*m | duration {duration:g} s | seed {seed}")
    eq = item["eq"]
    print(f"equilibrium     : Q_gen={eq.q_gen:.1f} W, "
          f"T_inf={eq.temp_equilibrium:.2f} degC, "
          f"tau_th={eq.thermal_time_constant:.0f} s")

    model = OverheatingModel()
    levels = {"healthy": 0.0, "moderate": 0.5, "severe": args.severity}
    runs = {}
    failed = 0
    for level, s in levels.items():
        if s == 0.0:
            runs[0.0] = (item["clean"],
                         OverheatingModel().apply(
                             item["clean"], item["times"], eq,
                             {"severity": 0.0}, duration, seed,
                             item["machine"])[1])
            continue
        res = verify(item, model, s)
        runs[s] = (res["faulted"], res["meta"])
        meta = res["meta"]
        print(f"\n--- {level}: severity {s:g} | eta_cool="
              f"{meta.defect['eta_cool_effective']:.2f} | "
              f"tau'={meta.defect['tau_th_effective_s']:.0f} s | "
              f"T_inf={meta.defect['t_inf_faulted_c']:.2f} degC")
        for name, ok, detail in res["checks"]:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name:<36} {detail}")
            failed += 0 if ok else 1

    # severity sweep for the summary panels
    for s in (0.2, 0.4, 0.6, 0.8, 1.0):
        if s not in runs:
            f_s, m_s = model.apply(item["clean"], item["times"], eq,
                                   {"severity": float(s), "onset_time_s": 0.0},
                                   duration, seed, item["machine"])
            runs[float(s)] = (f_s, m_s)

    # CSVs on a 10 Hz master grid (thermal-dominated mechanism)
    op_name = f"{item['op']['rpm']:g}rpm_{item['op']['load_nm']:g}Nm"
    for level, s in levels.items():
        record = item["sensors"].measure(runs[s][0], duration_s=duration)
        path = ROOT / "data" / f"overheating_{level}_sample.csv"
        record.to_frame(master_fs=MASTER_FS,
                        operating_point=op_name).to_csv(
            path, index=False, float_format="%.6f")
        print(f"  {path}  (rows={int(duration * MASTER_FS)})")

    png_path = ROOT / "results" / "overheating_fault_demo.png"
    plot_demo(item, runs, png_path)
    print(f"  {png_path}  ({png_path.stat().st_size / 1e3:.0f} KB)")
    print(f"  FaultMeta   : F3/overheating eta_cool="
          f"{runs[args.severity][1].defect['eta_cool_effective']:.2f}, "
          f"deterministic (rng_tags=())")

    if failed:
        print(f"\nRESULT: FAILED ({failed} check(s) did not pass)")
        return 1
    print("\nRESULT: ALL CHECKS PASSED -- F3 mechanism contract verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

