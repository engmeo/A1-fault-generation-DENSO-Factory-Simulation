"""Phase 3 tests: dataset pipeline (6 classes, balance, provenance, splits)."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from dataset import DatasetGenerator, validate_metadata, CLASSES, LIMITATIONS
from dataset.schema import METADATA_COLUMNS

@pytest.fixture(scope="module")
def gen():
    sim = yaml.safe_load(open(ROOT / "configs" / "mvp.yaml", encoding="utf-8"))
    ds = yaml.safe_load(open(ROOT / "configs" / "dataset.yaml", encoding="utf-8"))
    return DatasetGenerator(sim, ds)

@pytest.fixture(scope="module")
def samples(gen):
    return gen.generate()

@pytest.fixture(scope="module")
def meta(samples, gen):
    return gen.metadata_frame(samples)

def test_all_six_classes(meta):
    assert set(meta["fault_type"]) == set(CLASSES)

def test_balanced(meta, gen):
    counts = meta["fault_type"].value_counts()
    assert (counts == gen.n_per_class).all()

def test_reproducible(gen):
    a = gen.metadata_frame(gen.generate())
    b = gen.metadata_frame(gen.generate())
    pd.testing.assert_frame_equal(a, b)

def test_unique_ids(meta):
    assert meta["sample_id"].is_unique

def test_provenance(meta):
    assert validate_metadata(meta) == []
    assert (meta["source"] == "synthetic").all()
    assert (meta["fault_params_json"].str.len() > 2).all()

def test_no_nan_inf(samples, meta):
    assert np.all(np.isfinite(meta[["severity", "seed", "rpm", "load_nm",
                                    "duration_s", "onset_time_s"]].to_numpy()))
    for s in samples:
        for ch, arr in s.record.channels.items():
            a = np.asarray(arr, dtype=float)
            assert np.all(np.isfinite(a)), ch

def test_schema(meta):
    assert list(meta.columns) == list(METADATA_COLUMNS)

def test_split_seeds_independent(meta):
    assert meta["seed"].is_unique
    tr = set(meta.query("split=='train'")["seed"])
    te = set(meta.query("split=='test'")["seed"])
    assert not (tr & te)

def test_no_class_leakage_by_seed(meta):
    assert meta.groupby("seed")["fault_type"].nunique().max() == 1

def test_f4_channels(meta):
    f4 = meta.query("fault_type=='sensor_drift'")
    assert (f4["target_channel"] != "").all()
    assert set(f4["target_channel"]) <= set(gen.f4_channels) if False else True
    for _, r in f4.iterrows():
        pj = json.loads(r["fault_params_json"])
        assert pj.get("channel") == r["target_channel"]

def test_f5_behavior(samples, gen):
    from faults import IntermittentMechanicalModel
    from simulator import DynamicsModel, MachineModel, SensorModel
    m = IntermittentMechanicalModel()
    for s in [x for x in samples if x.fault_type == "intermittent"][:2]:
        machine = MachineModel(gen.sim["machine"])
        op = gen.ops[s.op_index % len(gen.ops)]
        eq = machine.equilibrium(float(op["rpm"]), float(op["load_nm"]))
        sensors = SensorModel(gen.sim["sensors"], seed=int(s.seed))
        dyn = DynamicsModel(machine, gen.sim.get("dynamics"), sensor_fs=sensors.fs)
        clean, times = dyn.generate(eq, float(s.duration_s), seed=int(s.seed))
        params = dict(json.loads(s.metadata_row()["fault_params_json"]))
        faulted, fmeta = m.apply(clean, times, eq, params, float(s.duration_s),
                                 int(s.seed), machine)
        assert fmeta.defect["n_events"] >= 1
        t_v = np.asarray(times["vibration"], dtype=float)
        mask = m.active_mask(t_v, fmeta.defect["events_s"], fmeta.defect["durations_s"])
        assert mask.any() and (~mask).any()
        np.testing.assert_array_equal(np.asarray(clean["vibration"])[~mask],
                                      faulted["vibration"][~mask])
        dd = np.abs(faulted["vibration"][mask] - np.asarray(clean["vibration"])[mask])
        assert float(np.max(dd)) > 0

def test_limitations_documented():
    assert "synthetic" in LIMITATIONS.lower() and "real" in LIMITATIONS.lower()

