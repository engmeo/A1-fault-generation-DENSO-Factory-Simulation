"""A1 F5 intermittent fault demo: healthy + F5 runs, windows plot."""
from __future__ import annotations
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from faults import IntermittentMechanicalModel
from simulator import DynamicsModel, MachineModel, SensorModel
DUR = 30.0
SEED = 7
PARAMS = {"severity": 0.7, "onset_time_s": 0.0,
          "pattern": {"active_s": 0.5, "inactive_s": 1.5}}

def main() -> int:
    with open(ROOT / "configs" / "mvp.yaml", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    machine = MachineModel(config["machine"])
    sensors = SensorModel(config["sensors"], seed=SEED)
    dyn = DynamicsModel(machine, sensor_fs=sensors.fs)
    op = config["machine"]["operating_points"][0]
    eq = machine.equilibrium(op["rpm"], op["load_nm"])
    clean, times = dyn.generate(eq, DUR, seed=SEED)
    model = IntermittentMechanicalModel()
    faulted, meta = model.apply(clean, times, eq, dict(PARAMS), DUR, SEED, machine)
    healthy_rec = sensors.measure(clean, duration_s=DUR)
    fault_rec = sensors.measure(faulted, duration_s=DUR)
    tag = f"op0_rpm{op['rpm']}_load{op['load_nm']}"
    hf = healthy_rec.to_frame(operating_point=tag)
    ff = fault_rec.to_frame(operating_point=tag)
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    hp = ROOT / "data" / "healthy_intermittent_demo.csv"
    fp = ROOT / "data" / "f5_intermittent_demo.csv"
    hf.to_csv(hp, index=False); ff.to_csv(fp, index=False)
    print(f"Wrote CSV: {hp} rows={len(hf)}")
    print(f"Wrote CSV: {fp} rows={len(ff)}")
    print(f"events={meta.defect['n_events']} duty={meta.defect['duty_cycle']:.3f}")
    t_v = np.asarray(times["vibration"])
    mask = model.active_mask(t_v, meta.defect["events_s"], meta.defect["durations_s"])
    seg = min(6.0, DUR)
    sel = t_v < seg
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    axes[0].plot(t_v[sel], np.asarray(clean["vibration"])[sel], lw=0.8, label="healthy")
    axes[0].plot(t_v[sel], faulted["vibration"][sel], lw=0.8, alpha=0.8, label="F5")
    axes[0].set_ylabel("vibration")
    axes[0].set_title("F5 intermittent: active bursts vs inactive healthy")
    axes[0].legend(fontsize=8)
    for st, du in zip(meta.defect["events_s"], meta.defect["durations_s"]):
        if st < seg:
            axes[0].axvspan(st, min(st + du, seg), color="orange", alpha=0.25)
    axes[1].plot(t_v[sel], mask[sel].astype(float), lw=1.0)
    axes[1].set_xlabel("t [s]"); axes[1].set_ylabel("active")
    axes[1].set_title("fault-active windows")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    pp = ROOT / "results" / "intermittent_fault_demo.png"
    fig.savefig(pp, dpi=120); plt.close(fig)
    print(f"Wrote PNG: {pp}")
    print("Demo completed successfully.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
