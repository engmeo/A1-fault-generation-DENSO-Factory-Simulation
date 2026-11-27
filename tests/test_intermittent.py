"""F5 intermittent mechanical fault tests (taxonomy F5 contract)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest
import yaml
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from faults import IntermittentMechanicalModel, FaultError
from simulator import DynamicsModel, MachineModel
CONFIG_PATH = ROOT / "configs" / "mvp.yaml"
DUR = 30.0
FS_V = 10000.0
FS_T = 100.0
FS_TH = 1.0
SEED = 7
PAT = {"severity": 0.7, "onset_time_s": 0.0,
       "pattern": {"active_s": 0.5, "inactive_s": 1.5}}

@pytest.fixture(scope="module")
def ctx():
    with open(CONFIG_PATH, encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    machine = MachineModel(config["machine"])
    op = config["machine"]["operating_points"][0]
    eq = machine.equilibrium(op["rpm"], op["load_nm"])
    dyn = DynamicsModel(machine, sensor_fs={"speed": FS_T, "torque": FS_T,
        "current": FS_T, "temperature": FS_TH, "vibration": FS_V})
    clean, times = dyn.generate(eq, DUR, seed=SEED)
    return {"machine": machine, "eq": eq, "clean": clean, "times": times}

@pytest.fixture(scope="module")
def model():
    return IntermittentMechanicalModel()

def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))

def kurt(x):
    z = np.asarray(x, dtype=float); z = (z - z.mean()) / (z.std() or 1.0)
    return float(np.mean(z ** 4))

def test_severity_zero_is_healthy(ctx, model):
    out, meta = model.apply(ctx["clean"], ctx["times"], ctx["eq"],
        {"severity": 0.0}, DUR, SEED, ctx["machine"])
    for ch in ctx["clean"]:
        np.testing.assert_array_equal(np.asarray(ctx["clean"][ch]), out[ch])
    assert meta.severity == 0.0 and meta.defect["n_events"] == 0

def test_deterministic(ctx, model):
    a, _ = model.apply(ctx["clean"], ctx["times"], ctx["eq"], dict(PAT), DUR, SEED, ctx["machine"])
    b, _ = model.apply(ctx["clean"], ctx["times"], ctx["eq"], dict(PAT), DUR, SEED, ctx["machine"])
    for ch in a:
        np.testing.assert_array_equal(a[ch], b[ch])
    c, _ = model.apply(ctx["clean"], ctx["times"], ctx["eq"], dict(PAT), DUR, SEED + 1, ctx["machine"])
    assert not np.allclose(a["vibration"], c["vibration"])

def test_inactive_matches_healthy(ctx, model):
    out, meta = model.apply(ctx["clean"], ctx["times"], ctx["eq"], dict(PAT), DUR, SEED, ctx["machine"])
    t_v = np.asarray(ctx["times"]["vibration"], dtype=float)
    mask = model.active_mask(t_v, meta.defect["events_s"], meta.defect["durations_s"])
    assert mask.any() and (~mask).any()
    np.testing.assert_array_equal(np.asarray(ctx["clean"]["vibration"])[~mask], out["vibration"][~mask])
    t_t = np.asarray(ctx["times"]["torque"], dtype=float)
    mt = model.active_mask(t_t, meta.defect["events_s"], meta.defect["durations_s"])
    tau = 0.05
    tail = 6.0 * tau
    far = np.ones(len(t_t), dtype=bool)
    for st, du in zip(meta.defect["events_s"], meta.defect["durations_s"]):
        far &= ~((t_t >= float(st) - tail) & (t_t < float(st) + float(du) + tail))
    assert far.any()
    np.testing.assert_allclose(out["torque"][far], np.asarray(ctx["clean"]["torque"])[far], rtol=0, atol=1e-9)

def test_active_shows_manifestation(ctx, model):
    out, meta = model.apply(ctx["clean"], ctx["times"], ctx["eq"], dict(PAT), DUR, SEED, ctx["machine"])
    t_v = np.asarray(ctx["times"]["vibration"], dtype=float)
    mask = model.active_mask(t_v, meta.defect["events_s"], meta.defect["durations_s"])
    d = np.abs(out["vibration"][mask] - np.asarray(ctx["clean"]["vibration"])[mask])
    assert float(np.max(d)) > 2.0 * rms(ctx["clean"]["vibration"])
    assert kurt(out["vibration"][mask]) > kurt(np.asarray(ctx["clean"]["vibration"])[mask])
    assert float(np.max(np.abs(out["torque"] - np.asarray(ctx["clean"]["torque"])))) > 0

def test_expected_timing(ctx, model):
    out, meta = model.apply(ctx["clean"], ctx["times"], ctx["eq"], dict(PAT), DUR, SEED, ctx["machine"])
    ev = meta.defect["events_s"]
    assert len(ev) == 15
    assert ev[0] == pytest.approx(0.0) and ev[1] == pytest.approx(2.0)
    assert all(abs(dd - 0.5) < 1e-9 for dd in meta.defect["durations_s"])
    assert meta.defect["duty_cycle"] == pytest.approx(15 * 0.5 / DUR)

def test_severity_scales(ctx, model):
    lo, _ = model.apply(ctx["clean"], ctx["times"], ctx["eq"], dict(PAT, severity=0.2), DUR, SEED, ctx["machine"])
    hi, _ = model.apply(ctx["clean"], ctx["times"], ctx["eq"], dict(PAT, severity=0.9), DUR, SEED, ctx["machine"])
    t_v = np.asarray(ctx["times"]["vibration"], dtype=float)
    win = t_v < 0.5
    assert rms(hi["vibration"][win] - np.asarray(ctx["clean"]["vibration"])[win]) > rms(lo["vibration"][win] - np.asarray(ctx["clean"]["vibration"])[win])
    _, mlo = model.apply(ctx["clean"], ctx["times"], ctx["eq"], {"severity": 0.2}, DUR, SEED, ctx["machine"])
    _, mhi = model.apply(ctx["clean"], ctx["times"], ctx["eq"], {"severity": 0.9}, DUR, SEED, ctx["machine"])
    assert mhi.defect["lambda_per_hour"] > mlo.defect["lambda_per_hour"]
    assert mhi.defect["burst_peak"] > mlo.defect["burst_peak"]

def test_transitions(ctx, model):
    out, meta = model.apply(ctx["clean"], ctx["times"], ctx["eq"], dict(PAT), DUR, SEED, ctx["machine"])
    t_v = np.asarray(ctx["times"]["vibration"], dtype=float)
    mask = model.active_mask(t_v, meta.defect["events_s"], meta.defect["durations_s"])
    edge = np.diff(mask.astype(int))
    assert int(np.sum(edge == 1)) == 14 and int(np.sum(edge == -1)) == 15
    assert float(t_v[np.argmax(edge == 1)]) == pytest.approx(2.0, abs=1e-3)

def test_no_nan_inf_schema(ctx, model):
    out, meta = model.apply(ctx["clean"], ctx["times"], ctx["eq"], dict(PAT), DUR, SEED, ctx["machine"])
    assert set(out) == set(ctx["clean"])
    for ch in out:
        assert out[ch].shape == np.asarray(ctx["clean"][ch]).shape
        assert np.all(np.isfinite(out[ch]))
    for ch in ("speed", "temperature"):
        np.testing.assert_array_equal(np.asarray(ctx["clean"][ch]), out[ch])

def test_provenance(ctx, model):
    out, meta = model.apply(ctx["clean"], ctx["times"], ctx["eq"], dict(PAT), DUR, SEED, ctx["machine"])
    assert meta.fault_id == "F5" and meta.severity == pytest.approx(0.7)
    assert meta.onset_time_s == pytest.approx(0.0) and meta.seed == SEED
    assert tuple(meta.affected_channels) == ("vibration", "torque", "current")
    assert meta.defect["mechanism"] == "loose_part_contact"
    assert meta.defect["resonance_hz"] > 0 and meta.rng_tags == model._RNG_TAGS
    assert "severity" in meta.params

def test_not_white_noise(ctx, model):
    out, meta = model.apply(ctx["clean"], ctx["times"], ctx["eq"], dict(PAT), DUR, SEED, ctx["machine"])
    t_v = np.asarray(ctx["times"]["vibration"], dtype=float)
    mask = model.active_mask(t_v, meta.defect["events_s"], meta.defect["durations_s"])
    resid = out["vibration"][mask] - np.asarray(ctx["clean"]["vibration"])[mask]
    sp = np.abs(np.fft.rfft(resid - resid.mean()))
    fr = np.fft.rfftfreq(len(resid), 1.0 / FS_V)
    band = (fr > 1500) & (fr < 3300)
    assert float(np.sum(sp[band])) > 0.5 * float(np.sum(sp))
    with pytest.raises(FaultError):
        model.apply(ctx["clean"], ctx["times"], ctx["eq"], {"severity": 1.5}, DUR, SEED)
