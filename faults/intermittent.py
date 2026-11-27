"""F5 -- Intermittent mechanical fault (docs/fault_taxonomy.md, section F5)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import FaultError, FaultMeta, FaultModel
from simulator.noise import child_rng

__all__ = ["IntermittentMechanicalModel"]

DEFAULT_PARAMS: dict[str, Any] = {
    "severity": 0.6,
    "lambda_min_per_hour": 5.0,
    "lambda_max_per_hour": 60.0,
    "duration_min_s": 0.010,
    "duration_max_s": 0.200,
    "duration_scale_exp": 0.5,
    "burst_gain": 6.0,
    "burst_exp": 1.0,
    "resonance_hz": 2400.0,
    "impulse_decay_s": 0.004,
    "torque_gain": 0.10,
    "inertia_smooth_s": 0.05,
    "onset_time_s": 0.0,
    "pattern": None,
    "motor": {"kt_nm_per_a": 1.2, "i_noload_a": 1.6},
}


def _fs(times: np.ndarray) -> float:
    n = len(times)
    span = float(times[-1] - times[0])
    if not (n > 1 and span > 0.0):
        raise FaultError("time grid must be a monotonically increasing 1-D grid")
    return (n - 1) / span


def _lowpass_kernel(fs: float, tau_s: float) -> np.ndarray:
    k_len = max(3, int(round(6.0 * float(tau_s) * float(fs))))
    k = np.exp(-np.arange(k_len, dtype=float) / (max(float(tau_s), 1e-6) * float(fs)))
    s = float(np.sum(k))
    return k / (s if s > 1e-12 else 1.0)


def schedule_events_poisson(duration_s, onset_time_s, lam_per_s, seed, tag="f5_arrivals"):
    rng = child_rng(seed, tag)
    horizon = float(duration_s) - float(onset_time_s)
    if horizon <= 0.0 or lam_per_s <= 0.0:
        return np.empty(0), np.empty(0)
    starts: list[float] = []
    t = float(onset_time_s) + float(rng.exponential(1.0 / lam_per_s))
    guard = 0
    while t < float(duration_s) and guard < 100000:
        starts.append(t)
        t += float(rng.exponential(1.0 / lam_per_s))
        guard += 1
    starts = np.asarray(starts, dtype=float)
    gaps = np.diff(np.concatenate(([float(onset_time_s)], starts)))
    return starts, gaps
class IntermittentMechanicalModel(FaultModel):
    fault_id = "F5"
    name = "intermittent_mechanical"
    affected_channels = ("vibration", "torque", "current")
    DEFAULT_PARAMS = DEFAULT_PARAMS
    _RNG_TAGS = ("f5_arrivals", "f5_durations", "f5_amplitudes", "f5_phases")

    def active_mask(self, t, events, durations):
        m = np.zeros(len(np.asarray(t)), dtype=bool)
        tt = np.asarray(t, dtype=float)
        for st, du in zip(np.atleast_1d(events), np.atleast_1d(durations)):
            m |= (tt >= float(st)) & (tt < float(st) + float(du))
        return m

    def apply(self, clean, times, eq, params=None, duration_s=None, seed=0,
              machine=None):
        p = self.resolve_params(params)
        s = float(p["severity"])
        onset = float(p.get("onset_time_s", 0.0))
        dur = float(duration_s) if duration_s is not None else float(times["vibration"][-1])
        out = {k: np.array(v, dtype=float, copy=True) for k, v in clean.items()}
        t_v = np.asarray(times["vibration"], dtype=float)
        t_t = np.asarray(times["torque"], dtype=float)
        fs_t = _fs(t_t)
        hrms = {k: float(np.sqrt(np.mean(np.asarray(v, dtype=float) ** 2)))
                for k, v in clean.items()}
        if s <= 0.0:
            meta = FaultMeta(fault_id=self.fault_id, label=self.name, severity=0.0,
                onset_mode="sudden", onset_time_s=onset, seed=int(seed),
                affected_channels=tuple(self.affected_channels),
                defect={"mechanism": "loose_part_contact", "severity": 0.0,
                    "lambda_per_hour": 0.0, "n_events": 0, "events_s": [],
                    "durations_s": [], "duty_cycle": 0.0,
                    "resonance_hz": float(p["resonance_hz"])},
                params=p, healthy_rms=hrms, rng_tags=tuple(self._RNG_TAGS))
            return out, meta
        lam_min = float(p["lambda_min_per_hour"]); lam_max = float(p["lambda_max_per_hour"])
        if lam_min < 0 or lam_max < 0 or lam_max < lam_min:
            raise FaultError("require 0 <= lambda_min <= lambda_max")
        lam_hour = lam_min + s * (lam_max - lam_min)
        lam_s = lam_hour / 3600.0
        pattern = p.get("pattern")
        if pattern is not None:
            try:
                act = float(pattern["active_s"]); ina = float(pattern["inactive_s"])
            except Exception as exc:
                raise FaultError(f"invalid pattern {pattern!r}: {exc}") from exc
            if not (act > 0.0 and ina >= 0.0):
                raise FaultError(f"invalid pattern {pattern!r}")
            sl: list[float] = []; dl: list[float] = []
            t = onset
            while t < dur:
                sl.append(t); dl.append(min(act, dur - t)); t += act + ina
            starts = np.asarray(sl, dtype=float); durs = np.asarray(dl, dtype=float)
            n_ev = len(starts)
            rng_a = child_rng(seed, self._RNG_TAGS[2]); rng_p = child_rng(seed, self._RNG_TAGS[3])
            amps = rng_a.uniform(0.7, 1.3, size=n_ev) if n_ev else np.empty(0)
            phis = rng_p.uniform(0.0, 2.0 * math.pi, size=n_ev) if n_ev else np.empty(0)
            gaps = np.diff(np.concatenate(([onset], starts))) if n_ev else np.empty(0)
        else:
            lo = float(p["duration_min_s"]); hi = float(p["duration_max_s"])
            if not (lo > 0.0 and hi >= lo):
                raise FaultError("require 0 < duration_min_s <= duration_max_s")
            starts, gaps = schedule_events_poisson(dur, onset, lam_s, int(seed), self._RNG_TAGS[0])
            n_ev = len(starts)
            rng_d = child_rng(seed, self._RNG_TAGS[1]); rng_a = child_rng(seed, self._RNG_TAGS[2])
            rng_p = child_rng(seed, self._RNG_TAGS[3])
            sc = 1.0 + float(p["duration_scale_exp"]) * s
            durs = rng_d.uniform(lo, hi, size=n_ev) * sc if n_ev else np.empty(0)
            amps = rng_a.uniform(0.7, 1.3, size=n_ev) if n_ev else np.empty(0)
            phis = rng_p.uniform(0.0, 2.0 * math.pi, size=n_ev) if n_ev else np.empty(0)
        rms_v = hrms.get("vibration", 0.0)
        if not np.isfinite(rms_v) or rms_v <= 0.0:
            rms_v = 1.0
        peak = float(p["burst_gain"]) * (s ** float(p["burst_exp"])) * rms_v
        f_res = float(p["resonance_hz"]); tau_d = float(p["impulse_decay_s"])
        vib_add = np.zeros(len(t_v))
        for st, du, am, ph in zip(np.atleast_1d(starts), np.atleast_1d(durs), np.atleast_1d(amps), np.atleast_1d(phis)):
            i0 = int(np.searchsorted(t_v, st))
            i1 = int(np.searchsorted(t_v, st + float(du)))
            ok = (i1 > i0) and (i0 < len(t_v))
            i1 = min(i1, len(t_v))
            tt = t_v[i0:i1] - float(st) if ok else np.empty(0)
            env = np.exp(-tt / max(tau_d, 1e-6)) if ok else np.empty(0)
            vv = peak * float(am) * env * np.sin(2.0 * math.pi * f_res * tt + float(ph)) if ok else 0.0
            if ok:
                vib_add[i0:i1] += vv
        out["vibration"] = out["vibration"] + vib_add
        kt = (machine.params["kt_nm_per_a"] if machine is not None else float(p["motor"]["kt_nm_per_a"]))
        spk = float(p["torque_gain"]) * s * float(eq.tau_elec)
        rect = np.zeros(len(t_t))
        for st, du, am in zip(np.atleast_1d(starts), np.atleast_1d(durs), np.atleast_1d(amps)):
            j0 = int(np.searchsorted(t_t, st)); j1 = int(np.searchsorted(t_t, st + float(du)))
            if j1 > j0 and j0 < len(t_t):
                rect[j0:min(j1, len(t_t))] += spk * float(am)
        sm = np.convolve(rect, _lowpass_kernel(fs_t, float(p["inertia_smooth_s"])), mode="same")
        out["torque"] = out["torque"] + sm
        out["current"] = out["current"] + sm / float(kt)
        duty = float(np.sum(durs) / dur) if dur > 0 else 0.0
        meta = FaultMeta(fault_id=self.fault_id, label=self.name, severity=s,
            onset_mode="sudden", onset_time_s=onset, seed=int(seed),
            affected_channels=tuple(self.affected_channels),
            defect={"mechanism": "loose_part_contact", "severity": s,
                "lambda_per_hour": float(lam_hour), "lambda_per_s": float(lam_s),
                "n_events": int(n_ev), "events_s": [float(v) for v in np.atleast_1d(starts)],
                "durations_s": [float(v) for v in np.atleast_1d(durs)],
                "inter_arrival_s": [float(v) for v in np.atleast_1d(gaps)],
                "duty_cycle": duty, "resonance_hz": f_res,
                "impulse_decay_s": tau_d, "burst_peak": float(peak),
                "torque_spike_peak": float(spk), "pattern": pattern},
            params=p, healthy_rms=hrms, rng_tags=tuple(self._RNG_TAGS))
        return out, meta


