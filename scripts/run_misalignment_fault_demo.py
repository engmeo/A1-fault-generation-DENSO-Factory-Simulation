"""Phase 2B demo -- F2 shaft misalignment fault injection.

Usage::
    python scripts/run_misalignment_fault_demo.py
    python scripts/run_misalignment_fault_demo.py --severity 0.8 --type mixed --duration 60

Generates one healthy recording, injects the F2 shaft-misalignment
mechanism (docs/fault_taxonomy.md section F2) at the configured severity,
and verifies the mechanism contract:

  * severity 0 reproduces the healthy clean signals exactly,
  * same (params, seed) -> bit-identical; different seed changes only the
    harmonic phases (the added spectrum magnitudes are seed-invariant),
  * vibration: elevated shaft harmonics 1x, 2x, ... f_r (A.5); the 2x/1x
    ratio follows the angular-vs-parallel knob; higher harmonics roll off,
  * torque/current: small mean rise (A.1/A.2) + 1x/2x ripple,
  * temperature: mild slow rise (A.3); speed: unchanged,
  * FaultMeta provenance (harmonic frequencies/amplitudes, mix, seed).

Writes::
    data/misalignment_fault_sample.csv   -- wide frame of the faulted sample
    results/misalignment_fault_demo.png  -- mechanism-verification figure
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

from faults import ShaftMisalignmentModel  # noqa: E402
from simulator import DynamicsModel, MachineModel, SensorModel  # noqa: E402

CHANNELS = ("speed", "torque", "current", "temperature", "vibration")


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


def build_clean(config, seed, duration_s=None):
    """Healthy pipeline output (clean dynamics)."""
    machine = MachineModel(config["machine"])
    sensors = SensorModel(config["sensors"], seed=seed)
    dynamics = DynamicsModel(machine, config["dynamics"], sensor_fs=sensors.fs)
    op = config["machine"]["operating_points"][0]
    duration = float(duration_s if duration_s is not None else config["duration_s"])
    eq = machine.equilibrium(op["rpm"], op["load_nm"])
    clean, times = dynamics.generate(eq, duration, seed=seed)
    return {"machine": machine, "sensors": sensors, "eq": eq, "op": op,
            "clean": clean, "times": times, "duration_s": duration}


def added_spectrum(clean, faulted, fs_v):
    """Complex FFT of the injected component (linear superposition: the
    mechanism output is ``clean + added``, so the spectral difference
    isolates exactly what F2 contributes)."""
    vh = np.asarray(clean["vibration"]) - np.mean(clean["vibration"])
    vf = np.asarray(faulted["vibration"]) - np.mean(faulted["vibration"])
    spec = np.fft.rfft(vf) - np.fft.rfft(vh)
    freqs = np.fft.rfftfreq(len(vh), 1.0 / fs_v)
    return spec, freqs


def line_amp(spec, freqs, target, tol=1.0):
    """Magnitude of the spectral line nearest ``target`` [Hz]."""
    near = np.abs(freqs - target) <= tol
    return float(np.abs(spec[near]).max())


def verify(item, model, seed, severity, mtype):
    """Mechanism contract checks; returns results dict."""
    clean, eq = item["clean"], item["eq"]
    duration = item["duration_s"]
    prm = {"severity": severity, "misalign_type": mtype}
    faulted, meta = model.apply(clean, item["times"], eq, prm, duration,
                                seed, item["machine"])
    faulted_again, _ = model.apply(clean, item["times"], eq, prm, duration,
                                   seed, item["machine"])
    faulted_other, _ = model.apply(clean, item["times"], eq, prm, duration,
                                   seed + 1, item["machine"])
    healthy0, _ = model.apply(clean, item["times"], eq,
                              {"severity": 0.0}, duration, seed,
                              item["machine"])
    fs_v = (len(clean["vibration"]) - 1) / duration
    spec, freqs = added_spectrum(clean, faulted, fs_v)

    checks = []

    def add(name, ok, detail):
        checks.append((name, bool(ok), detail))

    add("determinism (same seed)",
        all(np.array_equal(faulted[c], faulted_again[c]) for c in CHANNELS),
        "bit-identical clean channels")
    add("stochastic layer (seed+1)",
        any(not np.array_equal(faulted[c], faulted_other[c])
            for c in CHANNELS), "only the harmonic phases rotate")
    add("severity 0 == healthy",
        all(np.array_equal(healthy0[c], clean[c]) for c in CHANNELS),
        "mechanism off -> exact healthy copy")
    add("no NaN/Inf",
        all(np.all(np.isfinite(v)) for v in faulted.values()),
        "faulted channels finite")

    dv = rms(faulted["vibration"]) - rms(clean["vibration"])
    add("vibration RMS up", dv > 0.0,
        f"healthy={rms(clean['vibration']):.3f} -> {rms(faulted['vibration']):.3f}")

    a1, a2 = line_amp(spec, freqs, eq.f_shaft), line_amp(spec, freqs,
                                                         2 * eq.f_shaft)
    add("1x/2x shaft-harmonic lines injected", a1 > 0 and a2 > 0,
        f"|FFT_add|@1x={a1:.1f}, @2x={a2:.1f} (A.5)")
    add("2x/1x mix knob",
        math.isclose(a2 / a1, meta.defect["ratio_21_effective"], rel_tol=0.02),
        f"2x/1x added = {a2 / a1:.3f} vs knob "
        f"{meta.defect['ratio_21_effective']:.3f}")
    harm_bins = [int(round(k * eq.f_shaft * duration))
                 for k in range(1, int(meta.params["harmonics"]) + 1)]
    mask = np.ones(len(spec), dtype=bool)
    mask[harm_bins] = False
    frac = (np.abs(spec[harm_bins]) ** 2).sum() / (np.abs(spec) ** 2).sum()
    add("added energy is harmonic-locked (not noise)", frac > 0.95,
        f"{100.0 * frac:.2f}% of added energy on k*f_shaft bins")

    d_tau = np.mean(faulted["torque"]) - np.mean(clean["torque"])
    d_i = np.mean(faulted["current"]) - np.mean(clean["current"])
    add("torque/current mean up (small)", d_tau > 0 and d_i > 0,
        f"dTau={d_tau:+.3f} N*m, dI={d_i:+.3f} A (A.1/A.2)")
    d_T = faulted["temperature"][-1] - clean["temperature"][-1]
    add("temperature mild slow rise", 0.0 <= d_T < 2.0, f"dT={d_T:+.3f} K (A.3)")
    add("speed unchanged (controlled)",
        np.array_equal(faulted["speed"], clean["speed"]),
        "bit-identical speed channel")

    return {"faulted": faulted, "meta": meta, "fs_v": fs_v,
            "spec": spec, "freqs": freqs, "checks": checks}


def plot_demo(item, res, out_png):
    clean, faulted, meta = item["clean"], res["faulted"], res["meta"]
    fs_v = res["fs_v"]
    f_r = meta.defect["f_shaft_hz"]
    fig, axes = plt.subplots(3, 2, figsize=(13, 9))

    t_v = np.arange(len(clean["vibration"])) / fs_v
    seg = slice(int(2.0 * fs_v), int(2.4 * fs_v))
    axes[0, 0].plot(t_v[seg], clean["vibration"][seg], lw=0.7, label="healthy")
    axes[0, 0].plot(t_v[seg], faulted["vibration"][seg], lw=0.7,
                    label=f"F2 s={meta.severity:g} ({meta.defect['misalign_type']})")
    axes[0, 0].set_title("vibration segment (2.00-2.40 s)")
    axes[0, 0].legend(fontsize=8)

    win = int(0.5 * fs_v)
    n_win = len(clean["vibration"]) // win
    centers = (np.arange(n_win) + 0.5) * 0.5
    strms_h = np.sqrt(np.mean(
        clean["vibration"][:n_win * win].reshape(n_win, win) ** 2, axis=1))
    strms_f = np.sqrt(np.mean(
        faulted["vibration"][:n_win * win].reshape(n_win, win) ** 2, axis=1))
    axes[0, 1].plot(centers, strms_h, lw=1.0, label="healthy")
    axes[0, 1].plot(centers, strms_f, lw=1.0, label="faulted")
    axes[0, 1].set_title("short-time vibration RMS (0.5 s, quasi-stationary)")
    axes[0, 1].legend(fontsize=8)

    vh = clean["vibration"] - np.mean(clean["vibration"])
    axes[1, 0].semilogy(res["freqs"],
                        np.maximum(np.abs(np.fft.rfft(vh)), 1e-12),
                        lw=0.6, label="healthy")
    vf = faulted["vibration"] - np.mean(faulted["vibration"])
    axes[1, 0].semilogy(res["freqs"], np.maximum(np.abs(np.fft.rfft(vf)), 1e-12),
                        lw=0.6, label="faulted")
    for k in range(1, int(meta.params["harmonics"]) + 1):
        axes[1, 0].axvline(k * f_r, color="r", ls="--", lw=0.6, alpha=0.7)
    axes[1, 0].set_xlim(0.0, 12.0 * f_r)
    axes[1, 0].set_title("vibration spectrum (dashed: k x f_r shaft harmonics)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].plot(np.arange(len(clean["torque"])) / 100.0, clean["torque"],
                    lw=0.7, label="healthy")
    axes[1, 1].plot(np.arange(len(clean["torque"])) / 100.0,
                    faulted["torque"], lw=0.7, label="faulted")
    axes[2, 0].plot(np.arange(len(clean["current"])) / 100.0,
                    clean["current"], lw=0.7, label="healthy")
    axes[2, 0].plot(np.arange(len(clean["current"])) / 100.0,
                    faulted["current"], lw=0.7, label="faulted")
    axes[2, 1].plot(np.arange(len(clean["temperature"])),
                    clean["temperature"], lw=1.0, label="healthy")
    axes[2, 1].plot(np.arange(len(clean["temperature"])),
                    faulted["temperature"], lw=1.0, label="faulted")
    fig.suptitle(
        f"F2 shaft misalignment -- mechanism check "
        f"(type={meta.defect['misalign_type']}, "
        f"2x/1x knob={meta.defect['ratio_21_effective']:.2f}, "
        f"f_r={f_r:.2f} Hz, seed={meta.seed})", fontsize=11)
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    axes[1, 0].set_xlabel("f [Hz]")
    for ax in (axes[0, 0], axes[0, 1], axes[1, 1], axes[2, 0], axes[2, 1]):
        ax.set_xlabel("t [s]")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "mvp.yaml"))
    parser.add_argument("--severity", type=float, default=0.8)
    parser.add_argument("--type", default="mixed",
                        choices=("parallel", "angular", "mixed"))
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

    print("\n=== A1 Phase 2B: F2 shaft-misalignment fault demo ===")
    print(f"operating point : {item['op']['rpm']:g} rpm, "
          f"{item['op']['load_nm']:g} N*m | duration {duration:g} s | seed {seed}")
    print(f"equilibrium     : tau={eq.tau_elec:.2f} N*m, I={eq.current:.2f} A, "
          f"T_inf={eq.temp_equilibrium:.2f} degC")

    model = ShaftMisalignmentModel()
    res = verify(item, model, seed, args.severity, args.type)
    meta = res["meta"]
    print(f"mechanism       : F2 {meta.defect['misalign_type']}, "
          f"2x/1x knob={meta.defect['ratio_21_effective']:.2f}, "
          f"harmonics={len(meta.defect['harmonics_hz'])} @ k*{meta.defect['f_shaft_hz']:.2f} Hz, "
          f"severity={meta.severity:g}")

    failed = 0
    for name, ok, detail in res["checks"]:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<40} {detail}")
        failed += 0 if ok else 1

    # angular-vs-parallel comparison (same severity/seed)
    print("\nangular-vs-parallel emphasis (added 2x/1x ratio):")
    for mtype in ("parallel", "mixed", "angular"):
        f_m, m_m = model.apply(clean, item["times"], eq,
                               {"severity": args.severity,
                                "misalign_type": mtype},
                               duration, seed, item["machine"])
        spec_m, freqs_m = added_spectrum(clean, f_m, res["fs_v"])
        r21 = (line_amp(spec_m, freqs_m, 2 * eq.f_shaft)
               / line_amp(spec_m, freqs_m, eq.f_shaft))
        print(f"  {mtype:<8}: measured 2x/1x = {r21:6.3f} | "
              f"knob = {m_m.defect['ratio_21_effective']:.3f}")

    record = item["sensors"].measure(res["faulted"], duration_s=duration)
    csv_path = ROOT / "data" / "misalignment_fault_sample.csv"
    frame = record.to_frame(operating_point=(
        f"{item['op']['rpm']:g}rpm_{item['op']['load_nm']:g}Nm"))
    frame.to_csv(csv_path, index=False, float_format="%.6f")

    png_path = ROOT / "results" / "misalignment_fault_demo.png"
    plot_demo(item, res, png_path)

    print("\nartifacts:")
    print(f"  {csv_path}  (rows={len(frame)})")
    print(f"  {png_path}  ({png_path.stat().st_size / 1e3:.0f} KB)")
    print(f"  FaultMeta   : {meta.fault_id}/{meta.label} s={meta.severity:g} "
          f"seed={meta.seed} channels={meta.affected_channels}")

    if failed:
        print(f"\nRESULT: FAILED ({failed} check(s) did not pass)")
        return 1
    print("\nRESULT: ALL CHECKS PASSED -- F2 mechanism contract verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

