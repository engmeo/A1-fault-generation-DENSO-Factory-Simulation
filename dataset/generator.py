"""Phase 3 -- DatasetGenerator: simulator + F1-F5 -> labeled samples."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from faults import (
    BearingDegradationModel,
    FaultMeta,
    IntermittentMechanicalModel,
    OverheatingModel,
    SensorDriftModel,
    ShaftMisalignmentModel,
)
from simulator import DynamicsModel, MachineModel, SensorModel

from .schema import CLASSES, FAULT_IDS, SPLITS, canonicalize

_FAULT_MODELS = {
    "bearing_degradation": BearingDegradationModel,
    "shaft_misalignment": ShaftMisalignmentModel,
    "overheating": OverheatingModel,
    "sensor_drift": SensorDriftModel,
    "intermittent": IntermittentMechanicalModel,
}


@dataclass
class Sample:
    sample_id: str
    fault_type: str
    severity: float
    seed: int
    split: str
    op_index: int
    rpm: float
    load_nm: float
    duration_s: float
    record: Any
    meta: FaultMeta | None
    target_channel: str = ""
    fault_params: dict[str, Any] = field(default_factory=dict)

    def metadata_row(self) -> dict[str, Any]:
        onset_mode = self.meta.onset_mode if self.meta else "none"
        onset_t = float(self.meta.onset_time_s) if self.meta else 0.0
        fid = FAULT_IDS.get(self.fault_type, "")
        return {
            "sample_id": self.sample_id,
            "fault_type": self.fault_type,
            "fault_id": fid,
            "severity": float(self.severity),
            "seed": int(self.seed),
            "split": self.split,
            "operating_point": f"{self.rpm:g}rpm_{self.load_nm:g}Nm",
            "op_index": int(self.op_index),
            "rpm": float(self.rpm),
            "load_nm": float(self.load_nm),
            "duration_s": float(self.duration_s),
            "onset_mode": onset_mode,
            "onset_time_s": onset_t,
            "target_channel": self.target_channel,
            "fault_params_json": json.dumps(self.fault_params, sort_keys=True, default=str),
            "source": "synthetic",
        }

def _stable_seed(master: int, *parts: str) -> int:
    h = hashlib.sha256(f"{int(master)}|{'|'.join(parts)}".encode()).digest()
    return int.from_bytes(h[:4], "big") % (2 ** 31 - 1)


class DatasetGenerator:
    """Generate balanced, split, provenance-tagged synthetic datasets."""

    def __init__(self, sim_config, ds_config=None) -> None:
        self.sim = copy.deepcopy(sim_config)
        self.cfg: dict[str, Any] = dict(ds_config or {})
        self.master_seed = int(self.cfg.get("seed", sim_config.get("seed", 42)))
        self.duration_s = float(self.cfg.get("duration_s", 6.0))
        self.n_per_class = int(self.cfg.get("samples_per_class", 6))
        raw_classes = self.cfg.get("classes", list(CLASSES))
        self.classes = [canonicalize(c) for c in raw_classes]
        sev = self.cfg.get("severity", {}) or {}
        self.sev_mode = str(sev.get("mode", "uniform"))
        self.sev_min = float(sev.get("min", 0.4))
        self.sev_max = float(sev.get("max", 0.9))
        sp = self.cfg.get("splits", {}) or {}
        self.split_fracs = {"train": float(sp.get("train", 0.5)),
                            "val": float(sp.get("val", 0.25)),
                            "test": float(sp.get("test", 0.25))}
        self.f4_channels = [str(c) for c in self.cfg.get("f4_channels", ["temperature"])]
        self.fault_params = copy.deepcopy(self.cfg.get("fault_params", {}) or {})
        ops = self.cfg.get("operating_points", None)
        self.ops = ops if ops else list(self.sim["machine"]["operating_points"])

    def generate_sample(self, fault_type, severity=None, op_index=0, seed=0,
                        target_channel=None, duration_s=None,
                        fault_params=None, split="train") -> Sample:
        ft = canonicalize(fault_type)
        dur = float(duration_s or self.duration_s)
        machine = MachineModel(self.sim["machine"])
        sensors = SensorModel(self.sim["sensors"], seed=int(seed))
        dyn = DynamicsModel(machine, self.sim.get("dynamics"), sensor_fs=sensors.fs)
        op = self.ops[int(op_index) % len(self.ops)]
        eq = machine.equilibrium(float(op["rpm"]), float(op["load_nm"]))
        clean, times = dyn.generate(eq, dur, seed=int(seed))
        if ft == "healthy":
            rec = sensors.measure(clean, duration_s=dur)
            sid = self._sample_id(ft, seed, op_index, 0.0, split, "")
            return Sample(sid, ft, 0.0, int(seed), split, int(op_index),
                          float(op["rpm"]), float(op["load_nm"]), dur, rec, None, "",
                          {"mechanism": "none", "severity": 0.0})
        sev = 0.6 if severity is None else float(severity)
        extra = dict(self.fault_params.get(ft, {}) or {})
        if fault_params:
            extra.update(copy.deepcopy(fault_params))
        extra["severity"] = sev
        tchan = ""
        if ft == "sensor_drift" and "channel" not in extra:
            tchan = target_channel or self.f4_channels[0]
            extra["channel"] = tchan
        elif ft == "sensor_drift":
            tchan = str(extra.get("channel", target_channel or ""))
        model = _FAULT_MODELS[ft]()
        faulted, meta = model.apply(clean, times, eq, extra, dur, int(seed), machine)
        rec = sensors.measure(faulted, duration_s=dur)
        sid = self._sample_id(ft, seed, op_index, sev, split, tchan)
        return Sample(sid, ft, sev, int(seed), split, int(op_index),
                      float(op["rpm"]), float(op["load_nm"]), dur, rec, meta,
                      tchan, copy.deepcopy(extra))
    def generate_healthy(self, **kw: Any) -> Sample:
        return self.generate_sample("healthy", severity=0.0, **kw)

    def generate(self) -> list:
        out: list = []
        for ft in self.classes:
            for i in range(self.n_per_class):
                split = self._split_for(ft, i)
                seed = _stable_seed(self.master_seed, "sample", ft, str(i))
                sev = self._draw_severity(ft, i)
                tc = self.f4_channels[i % len(self.f4_channels)] if ft == "sensor_drift" else None
                out.append(self.generate_sample(ft, severity=sev, op_index=i % len(self.ops),
                                                seed=seed, target_channel=tc, split=split))
        return out

    def metadata_frame(self, samples: list) -> pd.DataFrame:
        import dataset.schema as sch
        return pd.DataFrame([s.metadata_row() for s in samples],
                            columns=list(sch.METADATA_COLUMNS))

    def save(self, samples: list, out_dir: str) -> dict:
        from pathlib import Path
        import dataset.schema as sch
        co = (self.cfg.get("output", {}) or {})
        root = Path(out_dir)
        sig_dir = root / co.get("signals", "signals")
        sig_dir.mkdir(parents=True, exist_ok=True)
        for s in samples:
            fr = s.record.to_frame(operating_point=f"{s.rpm:g}rpm_{s.load_nm:g}Nm")
            fr.to_csv(sig_dir / f"{s.sample_id}.csv", index=False)
        meta = self.metadata_frame(samples)
        mpath = root / co.get("metadata", "metadata.csv")
        meta.to_csv(mpath, index=False)
        by: dict = {"train": [], "val": [], "test": []}
        for s in samples:
            by[s.split].append(s.sample_id)
        spath = root / co.get("splits", "splits.json")
        spath.write_text(json.dumps({"fractions": self.split_fracs,
                                     "master_seed": self.master_seed,
                                     "counts": {k: len(v) for k, v in by.items()},
                                     "ids": by}, indent=2), encoding="utf-8")
        card = root / co.get("card", "dataset_card.md")
        card.write_text("# A1 synthetic dataset card (Phase 3, MVP)\n\n"
                        f"{sch.LIMITATIONS}\n\n- classes: {self.classes}\n"
                        f"- samples/class: {self.n_per_class}\n"
                        f"- duration_s: {self.duration_s}\n"
                        f"- master_seed: {self.master_seed}\n"
                        f"- splits: {self.split_fracs}\n", encoding="utf-8")
        return {"metadata": str(mpath), "signals": str(sig_dir),
                "splits": str(spath), "card": str(card)}

    def _sample_id(self, ft, seed, op, sev, split, tchan) -> str:
        raw = f"{ft}|{seed}|{op}|{sev:.4f}|{split}|{tchan}|{self.master_seed}"
        return f"{ft[:2]}-{hashlib.sha256(raw.encode()).hexdigest()[:12]}"

    def _split_for(self, ft, i) -> str:
        n = self.n_per_class
        n_tr = int(round(n * self.split_fracs["train"]))
        n_va = int(round(n * self.split_fracs["val"]))
        rot = _stable_seed(self.master_seed, "rot", ft) % max(n, 1)
        rank = (i + rot) % max(n, 1)
        if rank < n_tr:
            return "train"
        if rank < n_tr + n_va:
            return "val"
        return "test"

    def _draw_severity(self, ft, i) -> float:
        if ft == "healthy":
            return 0.0
        if self.sev_mode == "fixed":
            return float((self.sev_min + self.sev_max) / 2.0)
        h = _stable_seed(self.master_seed, "sev", ft, str(i))
        return float(self.sev_min + (h % 100000) / 100000.0 * (self.sev_max - self.sev_min))

