"""Phase 2A demo -- F1 bearing degradation fault injection.

Usage::
    python scripts/run_bearing_fault_demo.py
    python scripts/run_bearing_fault_demo.py --severity 0.8 --site outer --duration 60

Generates one healthy recording, injects the F1 bearing-degradation
mechanism (docs/fault_taxonomy.md section F1) at the configured severity,
and verifies the mechanism contract:

  * severity 0 reproduces the healthy clean signals exactly,
  * same (params, seed) -> bit-identical output; different seed differs,
  * vibration: impulsive bursts recurring at the kinematic defect frequency
    (BPFO/BPFI/BSF, A.4) + resonance-band energy rise; RMS up, kurtosis up,
  * torque/current: small mean rise via the friction coupling (A.1/A.2),
  * temperature: slow first-order rise (A.3); speed: unchanged,
  * FaultMeta provenance (defect frequencies, effective params, seed).

Writes::
    data/bearing_fault_sample.csv      -- wide frame of the faulted sample
    results/bearing_fault_demo.png     -- mechanism-verification figure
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
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from faults import BearingDegradationModel  # noqa: E402
from simulator import DynamicsModel, MachineModel, SensorModel  # noqa: E402

CHANNELS = ("speed", "torque", "current", "temperature", "vibration")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


def kurtosis(x: np.ndarray) -> float:
    z = np.asarray(x, dtype=float)
    z = (z - z.mean()) / (z.std() if z.std() > 0 else 1.0)
    return float(np.mean(z ** 4))


def build_clean(config, seed, duration_s=None):
    """Healthy pipeline output (clean dynamics + measured record)."""
    machine = MachineModel(config["machine"])
    sensors = SensorModel(config["sensors"], seed=seed)
    dynamics = DynamicsModel(machine, config["dynamics"], sensor_fs=sensors.fs)
    op = config["machine"]["operating_points"][0]
    duration = float(duration_s if duration_s is not None else config["duration_s"])
    eq = machine.equilibrium(op["rpm"], op["load_nm"])
    clean, times = dynamics.generate(eq, duration, seed=seed)
    return {"machine": machine, "sensors": sensors, "eq": eq, "op": op,
            "clean": clean, "times": times, "duration_s": duration}


def spectrum(x: np.ndarray, fs: float):
    x = np.asarray(x, dtype=float) - np.mean(x)
    return np.fft.rfftfreq(len(x), 1.0 / fs), np.abs(np.fft.rfft(x))


def short_time_rms(x: np.ndarray, fs: float, win_s: float = 0.5):
    win = max(1, int(round(win_s * fs)))
    n = len(x) // win
    if n == 0:
        return np.array([0.0]), np.array([rms(x)])
    trimmed = np.asarray(x[: n * win], dtype=float).reshape(n, win)
    centers = (np.arange(n) + 0.5) * win_s
    return centers, np.sqrt(np.mean(trimmed ** 2, axis=1))

def verify(clean, times, eq, model, machine, duration_s, seed, site, severity):
    """Mechanism contract checks; returns results dict."""
    prm = {"severity": severity, "defect_site": site}
    faulted, meta = model.apply(clean, times, eq, prm, duration_s, seed, machine)
    faulted_again, _ = model.apply(clean, times, eq, prm, duration_s, seed, machine)
    faulted_other, _ = model.apply(clean, times, eq, prm, duration_s,
                                   seed + 1, machine)
    healthy0, _ = model.apply(clean, times, eq,
                              {"severity": 0.0, "defect_site": site},
                              duration_s, seed, machine)

    checks: list[tuple[str, bool, str]] = []

    def add(name, ok, detail):
        checks.append((name, bool(ok), detail))

    same = all(np.array_equal(faulted[c], faulted_again[c]) for c in CHANNELS)
    add("determinism (same seed)", same, "bit-identical clean channels")
    diff = any(not np.array_equal(faulted[c], faulted_other[c])
               for c in CHANNELS)
    add("stochastic layer (seed+1)", diff, "fault realization changes")

    idem = all(np.array_equal(healthy0[c], clean[c]) for c in CHANNELS)
    add("severity 0 == healthy", idem, "mechanism off -> exact healthy copy")

    finite = all(np.all(np.isfinite(v)) for v in faulted.values())
    add("no NaN/Inf", finite, "faulted channels finite")

    dv = rms(faulted["vibration"]) - rms(clean["vibration"])
    add("vibration RMS up", dv > 0.0,
        f"healthy={rms(clean['vibration']):.3f} -> {rms(faulted['vibration']):.3f}")

    kv, kh = kurtosis(faulted["vibration"]), kurtosis(clean["vibration"])
    add("kurtosis up (impulsiveness)", kv > kh, f"healthy={kh:.2f} -> {kv:.2f}")

    fs_v = (len(clean["vibration"]) - 1) / duration_s
    f_def = meta.defect["f_defect_hz"]
    freqs, spec = spectrum(faulted["vibration"], fs_v)
    _, spec_h = spectrum(clean["vibration"], fs_v)
    band = (freqs >= meta.defect["f_resonance_hz"] - 400.0) & (
        freqs <= meta.defect["f_resonance_hz"] + 400.0)
    ratio = spec[band].sum() / max(spec_h[band].sum(), 1e-12)
    add("resonance-band energy up", ratio > 1.5,
        f"band energy x{ratio:.2f} @ {meta.defect['f_resonance_hz']:.0f} Hz")

    # Impact recurrence at the kinematic defect frequency: a spectral line
    # in x^2 (the burst train is AM at f_defect) -- mechanism, not noise.
    sq = np.asarray(faulted["vibration"]) ** 2
    sqh = np.asarray(clean["vibration"]) ** 2
    f2, sp2 = spectrum(sq, fs_v)
    _, sp2h = spectrum(sqh, fs_v)
    near = np.abs(f2 - f_def) <= 2.0
    line = sp2[near].max() / max(sp2h[near].max(), 1e-12)
    add(f"impact recurrence @ {f_def:.1f} Hz ({site})", line > 3.0,
        f"x^2 spectrum line x{line:.1f} vs healthy")

    d_tau = np.mean(faulted["torque"]) - np.mean(clean["torque"])
    d_i = np.mean(faulted["current"]) - np.mean(clean["current"])
    add("torque/current mean up (small)", d_tau > 0 and d_i > 0,
        f"dTau={d_tau:+.3f} N*m, dI={d_i:+.3f} A (A.1/A.2)")

    d_T = faulted["temperature"][-1] - clean["temperature"][-1]
    add("temperature slow rise", d_T >= 0.0, f"dT={d_T:+.3f} K (A.3)")

    d_speed = abs(np.mean(faulted["speed"]) - np.mean(clean["speed"]))
    add("speed unchanged (controlled)", d_speed < 1e-9,
        f"channel max diff={np.max(np.abs(faulted['speed'] - clean['speed'])):.3g}")

    return {"faulted": faulted, "meta": meta, "fs_v": fs_v, "checks": checks}


def plot_demo(clean, res, out_png):
    faulted, meta, fs_v = res["faulted"], res["meta"], res["fs_v"]
    site = meta.defect["site"]
    fig, axes = plt.subplots(3, 2, figsize=(13, 9))

    t_v = np.arange(len(clean["vibration"])) / fs_v
    seg = slice(int(2.0 * fs_v), int(2.25 * fs_v))
    axes[0, 0].plot(t_v[seg], clean["vibration"][seg], lw=0.7, label="healthy")
    axes[0, 0].plot(t_v[seg], faulted["vibration"][seg], lw=0.7,
                    label=f"F1 s={meta.severity:g}")
    axes[0, 0].set_title(f"vibration burst segment (2.00-2.25 s, {site} defect)")
    axes[0, 0].legend(fontsize=8)

    for name, sig in (("healthy", clean["vibration"]),
                      (f"F1 s={meta.severity:g}", faulted["vibration"])):
        c, r = short_time_rms(sig, fs_v)
        axes[0, 1].plot(c, r, lw=1.0, label=name)
    axes[0, 1].set_title("short-time vibration RMS (0.5 s windows)")
    axes[0, 1].legend(fontsize=8)

    freqs, spec = spectrum(faulted["vibration"], fs_v)
    _, spec_h = spectrum(clean["vibration"], fs_v)
    axes[1, 0].semilogy(freqs, np.maximum(spec, 1e-12), lw=0.6, label="faulted")
    axes[1, 0].semilogy(freqs, np.maximum(spec_h, 1e-12), lw=0.6, label="healthy")
    axes[1, 0].axvline(meta.defect["f_defect_hz"], color="r", ls="--", lw=0.8)
    axes[1, 0].axvline(meta.defect["f_resonance_hz"], color="g", ls="--", lw=0.8)
    axes[1, 0].set_title("vibration spectrum (red: defect freq, green: resonance)")
    axes[1, 0].legend(fontsize=8)

    t_t = np.arange(len(clean["torque"])) / 100.0  # torque fs = 100 Hz
    axes[1, 1].plot(t_t, clean["torque"], lw=0.8, label="healthy")
    axes[1, 1].plot(t_t, faulted["torque"], lw=0.8, label="faulted")
    axes[1, 1].set_title("torque (friction coupling, A.2)")
    axes[1, 1].legend(fontsize=8)

    axes[2, 0].plot(t_t, clean["current"], lw=0.8, label="healthy")
    axes[2, 0].plot(t_t, faulted["current"], lw=0.8, label="faulted")
    axes[2, 0].set_title("current (tau -> kt*I, A.1)")
    axes[2, 0].legend(fontsize=8)

    t_th = np.arange(len(clean["temperature"])) / 1.0  # thermal fs = 1 Hz
    axes[2, 1].plot(t_th, clean["temperature"], lw=1.0, label="healthy")
    axes[2, 1].plot(t_th, faulted["temperature"], lw=1.0, label="faulted")
    axes[2, 1].set_title("temperature (extra dissipation, A.3)")
    axes[2, 1].legend(fontsize=8)

    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    axes[1, 0].set_xlabel("f [Hz]")
    for ax in (axes[0, 0], axes[0, 1], axes[1, 1], axes[2, 0], axes[2, 1]):
        ax.set_xlabel("t [s]")
    fig.suptitle(
        f"F1 bearing degradation -- mechanism check (site={site}, "
        f"f_defect={meta.defect['f_defect_hz']:.1f} Hz, seed={meta.seed})",
        fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "mvp.yaml"))
    parser.add_argument("--severity", type=float, default=0.8)
    parser.add_argument("--site", default="outer",
                        choices=("outer", "inner", "ball"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args(argv)

    with open(args.config, "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    seed = int(args.seed if args.seed is not None else config["seed"])

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    item = build_clean(config, seed, duration_s=args.duration)
    clean, eq = item["clean"], item["eq"]
    duration = item["duration_s"]

    print("\n=== A1 Phase 2A: F1 bearing-degradation fault demo ===")
    print(f"operating point : {item['op']['rpm']:g} rpm, "
          f"{item['op']['load_nm']:g} N*m | duration {duration:g} s | seed {seed}")
    print(f"equilibrium     : tau={eq.tau_elec:.2f} N*m, I={eq.current:.2f} A, "
          f"T_inf={eq.temp_equilibrium:.2f} degC")

    model = BearingDegradationModel()
    res = verify(clean, item["times"], eq, model, item["machine"],
                 duration, seed, args.site, args.severity)
    meta = res["meta"]
    print(f"mechanism       : F1 {meta.defect['site']} defect, "
          f"f_defect={meta.defect['f_defect_hz']:.2f} Hz, "
          f"resonance={meta.defect['f_resonance_hz']:.0f} Hz, "
          f"severity={meta.severity:g}")

    failed = 0
    for name, ok, detail in res["checks"]:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<40} {detail}")
        failed += 0 if ok else 1

    record = item["sensors"].measure(res["faulted"], duration_s=duration)
    csv_path = ROOT / "data" / "bearing_fault_sample.csv"
    frame = record.to_frame(operating_point=(
        f"{item['op']['rpm']:g}rpm_{item['op']['load_nm']:g}Nm"))
    frame.to_csv(csv_path, index=False, float_format="%.6f")

    png_path = ROOT / "results" / "bearing_fault_demo.png"
    plot_demo(clean, res, png_path)

    print("\nartifacts:")
    print(f"  {csv_path}  (rows={len(frame)})")
    print(f"  {png_path}  ({png_path.stat().st_size / 1e3:.0f} KB)")
    print(f"  FaultMeta   : {meta.fault_id}/{meta.label} s={meta.severity:g} "
          f"seed={meta.seed} channels={meta.affected_channels}")

    if failed:
        print(f"\nRESULT: FAILED ({failed} check(s) did not pass)")
        return 1
    print("\nRESULT: ALL CHECKS PASSED -- F1 mechanism contract verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
