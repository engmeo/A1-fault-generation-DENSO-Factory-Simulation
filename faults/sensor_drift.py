"""F4 -- Sensor drift (docs/fault_taxonomy.md, section F4).

Mechanism
---------
A **measurement-chain** fault, not a machine fault (assumption B.7): aging,
thermal stress on the sensing element/electronics, contamination or connector
degradation introduce a *measurement error* on exactly one channel while the
true physical quantity is unaffected.  The simulated physics -- torque,
current, speed, thermal and vibration dynamics -- stays bit-identical to the
healthy reference; only the *measured value* of the targeted channel carries
the structured drift.  Families (taxonomy):

    offset:        x_meas = x_true + b          b = sign * s * k_fs * FS
    gain:          x_meas = g * x_true          g = 1 + sign * s * k_gain
    linear ramp:   b(tau) = sign * rate * w(tau), rate = s * k_rate * FS
    saturating:    b(tau) = sign * b_max * (1 - exp(-(tau-t0)/tau_drift))
    stuck:         x_meas = x_true(t_onset)     (reduced sensitivity)

Drift families are convenient models, not fitted transducer models (group B).
The discriminating property vs F1-F3/F5: only the measured value of one
channel changes; the truth signal is unmodified.

Severity ``s_drift in [0,1]`` scales the drift amplitude relative to the
sensor full scale (FS): ``offset = s * k_fs * FS`` and
``rate = s * k_rate * FS``; gain bounds ``gain = 1 +/- s * k_gain``.  FS and
the k-coefficients are configurable per channel so severity semantics stay
explicit.

Fully deterministic -- F4 has no stochastic component at all (the
"noise/rng seed" of the taxonomy is the *separable sensor noise* already in
``simulator.sensors``, not part of this mechanism).  ``severity == 0``
reproduces the healthy clean signals exactly.

Limitations (taxonomy F4): pure artifact, no feedback path into process
control (B.7); single-channel drift per sample (B.2); shape families are
group-B convenience models; vibration is not a supported drift target in the
taxonomy (impulsive broadband channel).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import FaultError, FaultMeta, FaultModel

__all__ = ["SensorDriftModel", "drift_shape", "full_scales"]

# Sensor full scales [FS] and physical spans, matching configs/mvp.yaml
# saturation ranges (taxonomy: severity relative to FS).
FS_TABLE: dict[str, dict[str, float]] = {
    "speed": {"full_scale": 3000.0, "lo": 0.0, "hi": 3000.0},
    "torque": {"full_scale": 100.0, "lo": 0.0, "hi": 100.0},
    "current": {"full_scale": 100.0, "lo": 0.0, "hi": 100.0},
    "temperature": {"full_scale": 190.0, "lo": -40.0, "hi": 150.0},
}

DEFAULT_PARAMS: dict[str, Any] = {
    "severity": 0.6,               # s_drift in [0, 1] (0 = healthy)
    "channel": "temperature",      # speed | torque | current | temperature
    "family": "linear_ramp",       # offset | gain | linear_ramp | saturating
                                   # | stuck
    "k_fs": 0.05,                  # offset amplitude = s * k_fs * FS
    "k_rate": 0.20,                # ramp rate = s * k_rate * FS per hour
    "k_gain": 0.10,                # gain deviation = s * k_gain
    "sign": 1.0,                   # +1 (positive bias) | -1 (negative bias)
    "tau_drift_s": 120.0,          # saturating/ramp shape time constant [s]
    "onset": "instantaneous",      # instantaneous (shape starts at t0) |
                                   # gradual (smooth engagement ramp)
    "onset_time_s": 0.0,           # drift start inside the sample [s]
    "ramp_duration_s": 0.0,        # gradual onset engagement ramp [s]
}


def full_scales() -> dict[str, dict[str, float]]:
    """Copy of the per-channel full-scale / span table."""
    return {ch: dict(v) for ch, v in FS_TABLE.items()}


def drift_shape(t: np.ndarray, family: str, onset_time_s: float,
                tau_drift_s: float, onset: str, ramp_duration_s: float
                ) -> np.ndarray:
    """Normalized engagement shape ``w(tau)`` in [0, 1].

    ``offset``/``gain``/``stuck`` engage as a step at the onset time
    (taxonomy "instantaneous offset" option); ``linear_ramp`` grows linearly
    from the onset and ``saturating`` rises exponentially with
    ``tau_drift_s`` -- both gradual by nature.  A ``gradual`` onset
    additionally smooths the engagement over ``ramp_duration_s``.
    """
    t = np.asarray(t, dtype=float)
    tc = np.clip(t - float(onset_time_s), 0.0, None)   # time since onset
    if family == "linear_ramp":
        w = np.minimum(tc / max(float(tau_drift_s), 1e-9), 1.0)
    elif family == "saturating":
        w = 1.0 - np.exp(-tc / max(float(tau_drift_s), 1e-9))
    elif family in ("offset", "gain", "stuck"):
        w = (tc >= 0.0).astype(float)                  # step at onset
    else:
        raise FaultError(f"unknown drift family {family!r}")
    if str(onset).lower() == "gradual" and float(ramp_duration_s) > 0.0:
        engage = np.clip((t - float(onset_time_s)) / float(ramp_duration_s),
                         0.0, 1.0)
        w = w * engage
    return np.clip(w, 0.0, 1.0)


def _fs(times) -> float:
    """Recover the sampling rate [Hz] from a time grid.

    Accepts any 1-D array-like (NumPy array, Pandas Series, or sequence);
    normalizes to a NumPy array first so indexing is always positional.
    """
    t = np.asarray(times, dtype=float).ravel()
    n = t.shape[0]

    if n < 2:
        raise FaultError("time grid must be a monotonically increasing 1-D grid")

    span = float(t[-1] - t[0])
    if not (span > 0.0):
        raise FaultError("time grid must be a monotonically increasing 1-D grid")

    return (n - 1) / span


class SensorDriftModel(FaultModel):
    fault_id = "F4"
    name = "sensor_drift"
    affected_channels = ("temperature", "current", "torque", "speed")
    DEFAULT_PARAMS = DEFAULT_PARAMS
    _SUPPORTED_CHANNELS = frozenset(["speed", "torque", "current", "temperature"])

    @staticmethod
    def _validate_channel(channel: str) -> str:
        ch = str(channel).strip()
        if ch not in SensorDriftModel._SUPPORTED_CHANNELS:
            raise FaultError(
                f"unsupported drift target channel {channel!r}; "
                f"must be one of {sorted(SensorDriftModel._SUPPORTED_CHANNELS)}"
            )
        return ch

    @staticmethod
    def _validate_family(family: str) -> str:
        f = str(family).strip()
        if f not in {"offset", "gain", "linear_ramp", "saturating", "stuck"}:
            raise FaultError(
                f"unknown drift family {family!r}; "
                "must be one of offset | gain | linear_ramp | saturating | stuck"
            )
        return f

    def apply(self, clean, times, eq, params, duration_s, seed, machine=None):
        merged = self.resolve_params(params)
        channel = self._validate_channel(merged["channel"])
        family = self._validate_family(merged["family"])
        sign = float(merged["sign"])
        onset = str(merged["onset"]).strip().lower()
        onset_time_s = float(merged["onset_time_s"])
        ramp_duration_s = float(merged["ramp_duration_s"])
        tau_drift_s = float(merged["tau_drift_s"])

        if onset not in {"instantaneous", "gradual"}:
            raise FaultError(
                f"unknown onset {merged['onset']!r}; "
                "expected 'instantaneous' or 'gradual'"
            )

        out = {name: np.array(sig, dtype=np.float64, copy=True)
               for name, sig in clean.items()}

        # times is a dict of per-channel time grids (from DynamicsModel.generate);
        # use the time grid for the channel being drifted.
        if isinstance(times, dict):
            if channel not in times:
                raise FaultError(
                    f"channel {channel!r} not found in times dict "
                    f"(available: {sorted(times)})"
                )
            t = np.asarray(times[channel], dtype=float)
        else:
            t = np.asarray(times, dtype=float)
        fs = _fs(t)
        s = float(merged["severity"])
        shape = drift_shape(
            t, family, onset_time_s, tau_drift_s, onset, ramp_duration_s
        )

        if family == "offset":
            fs_val = float(FS_TABLE[channel]["full_scale"])
            b = sign * s * float(merged["k_fs"]) * fs_val
            drift = b * shape
        elif family == "gain":
            k_gain = float(merged["k_gain"])
            gain = 1.0 + sign * s * k_gain
            drift = (gain - 1.0) * out[channel]
        elif family == "linear_ramp":
            fs_val = float(FS_TABLE[channel]["full_scale"])
            rate = s * float(merged["k_rate"]) * fs_val
            drift = sign * rate * shape * (1.0 / 3600.0) * fs
        elif family == "saturating":
            fs_val = float(FS_TABLE[channel]["full_scale"])
            b_max = sign * s * float(merged["k_fs"]) * fs_val
            drift = b_max * shape
        elif family == "stuck":
            idx0 = int(np.searchsorted(t, onset_time_s))
            idx0 = max(0, min(idx0, len(t) - 1))
            frozen = out[channel][idx0].copy()
            drift = frozen - out[channel]
        else:
            raise FaultError(f"unsupported drift family {family!r}")

        out[channel] = out[channel] + drift

        defect: dict[str, Any] = {
            "mechanism": "sensor_drift",
            "channel": channel,
            "family": family,
            "sign": sign,
            "severity": s,
            "onset_mode": onset,
            "onset_time_s": onset_time_s,
            "ramp_duration_s": ramp_duration_s,
            "tau_drift_s": tau_drift_s,
            "fs_hz": fs,
            "shape_max": float(np.max(shape)),
        }
        if family == "offset":
            fs_val = float(FS_TABLE[channel]["full_scale"])
            defect["offset_amplitude"] = float(sign * s * float(merged["k_fs"]) * fs_val)
        elif family == "gain":
            defect["gain"] = float(1.0 + sign * s * float(merged["k_gain"]))
        elif family == "linear_ramp":
            fs_val = float(FS_TABLE[channel]["full_scale"])
            defect["rate_per_hour"] = float(s * float(merged["k_rate"]) * fs_val)
            defect["rate_per_sample"] = float(s * float(merged["k_rate"]) * fs_val / 3600.0 * fs)
        elif family == "saturating":
            fs_val = float(FS_TABLE[channel]["full_scale"])
            defect["b_max"] = float(sign * s * float(merged["k_fs"]) * fs_val)
        elif family == "stuck":
            defect["frozen_value"] = float(frozen)
            defect["frozen_index"] = int(idx0)

        healthy_rms = {
            name: float(np.sqrt(np.mean(sig.astype(float) ** 2)))
            for name, sig in clean.items()
        }

        meta = FaultMeta(
            fault_id=self.fault_id,
            label=self.name,
            severity=s,
            onset_mode=onset,
            onset_time_s=onset_time_s,
            seed=int(seed),
            affected_channels=(channel,),
            defect=defect,
            params={k: merged[k] for k in merged},
            healthy_rms=healthy_rms,
            rng_tags=(),
        )
        return out, meta


class SensorDriftModel(FaultModel):
    """F4 -- Sensor drift (docs/fault_taxonomy.md, section F4).

    A measurement-chain fault: only the *measured* value of one configured
    channel is altered; the underlying machine state (truth) is never touched.
    """

    fault_id = "F4"
    name = "sensor_drift"
    affected_channels = ("temperature", "current", "torque", "speed")
    DEFAULT_PARAMS = DEFAULT_PARAMS

    _SUPPORTED_CHANNELS = frozenset(["speed", "torque", "current", "temperature"])

    @staticmethod
    def _validate_channel(channel: str) -> str:
        ch = str(channel).strip()
        if ch not in SensorDriftModel._SUPPORTED_CHANNELS:
            raise FaultError(
                f"unsupported drift target channel {channel!r}; "
                f"must be one of {sorted(SensorDriftModel._SUPPORTED_CHANNELS)}"
            )
        return ch

    @staticmethod
    def _validate_family(family: str) -> str:
        f = str(family).strip()
        if f not in {"offset", "gain", "linear_ramp", "saturating", "stuck"}:
            raise FaultError(
                f"unknown drift family {family!r}; "
                "must be one of offset | gain | linear_ramp | saturating | stuck"
            )
        return f

    def apply(self, clean, times, eq, params, duration_s, seed, machine=None):
        merged = self.resolve_params(params)
        channel = self._validate_channel(merged["channel"])
        family = self._validate_family(merged["family"])
        sign = float(merged["sign"])
        onset = str(merged["onset"]).strip().lower()
        onset_time_s = float(merged["onset_time_s"])
        ramp_duration_s = float(merged["ramp_duration_s"])
        tau_drift_s = float(merged["tau_drift_s"])

        out = {name: np.array(sig, dtype=np.float64, copy=True)
               for name, sig in clean.items()}

        # ``times`` may be a per-channel dict (from DynamicsModel.generate) or a
        # single 1-D array-like.  Drift is applied per-channel, so resolve the
        # targeted channel's native time grid; ``_fs`` normalizes to NumPy.
        if isinstance(times, dict):
            t = np.asarray(times[channel], dtype=float).ravel()
        else:
            t = np.asarray(times, dtype=float).ravel()

        fs = _fs(t)

        if onset not in {"instantaneous", "gradual"}:
            raise FaultError(
                f"unknown onset {merged['onset']!r}; "
                "expected 'instantaneous' or 'gradual'"
            )

        s = float(merged["severity"])
        shape = drift_shape(
            t, family, onset_time_s, tau_drift_s, onset, ramp_duration_s
        )

        if family == "offset":
            fs_val = float(FS_TABLE[channel]["full_scale"])
            b = sign * s * float(merged["k_fs"]) * fs_val
            drift = b * shape
        elif family == "gain":
            k_gain = float(merged["k_gain"])
            gain = 1.0 + sign * s * k_gain
            drift = (gain - 1.0) * out[channel]
        elif family == "linear_ramp":
            fs_val = float(FS_TABLE[channel]["full_scale"])
            rate = s * float(merged["k_rate"]) * fs_val  # per hour
            drift = sign * rate * shape * (1.0 / 3600.0) * fs
        elif family == "saturating":
            fs_val = float(FS_TABLE[channel]["full_scale"])
            b_max = sign * s * float(merged["k_fs"]) * fs_val
            drift = b_max * shape
        elif family == "stuck":
            idx0 = int(np.searchsorted(t, onset_time_s))
            idx0 = max(0, min(idx0, len(t) - 1))
            frozen = out[channel][idx0].copy()
            drift = frozen - out[channel]
        else:
            raise FaultError(f"unsupported drift family {family!r}")

        out[channel] = out[channel] + drift

        defect: dict[str, Any] = {
            "mechanism": "sensor_drift",
            "channel": channel,
            "family": family,
            "sign": sign,
            "severity": s,
            "onset_mode": onset,
            "onset_time_s": onset_time_s,
            "ramp_duration_s": ramp_duration_s,
            "tau_drift_s": tau_drift_s,
            "fs_hz": fs,
            "shape_max": float(np.max(shape)),
        }
        if family == "offset":
            fs_val = float(FS_TABLE[channel]["full_scale"])
            defect["offset_amplitude"] = float(
                sign * s * float(merged["k_fs"]) * fs_val
            )
        elif family == "gain":
            defect["gain"] = float(1.0 + sign * s * float(merged["k_gain"]))
        elif family == "linear_ramp":
            fs_val = float(FS_TABLE[channel]["full_scale"])
            defect["rate_per_hour"] = float(
                s * float(merged["k_rate"]) * fs_val
            )
            defect["rate_per_sample"] = float(
                s * float(merged["k_rate"]) * fs_val / 3600.0 * fs
            )
        elif family == "saturating":
            fs_val = float(FS_TABLE[channel]["full_scale"])
            defect["b_max"] = float(
                sign * s * float(merged["k_fs"]) * fs_val
            )
        elif family == "stuck":
            defect["frozen_value"] = float(frozen)
            defect["frozen_index"] = int(idx0)

        healthy_rms = {
            name: float(np.sqrt(np.mean(sig.astype(float) ** 2)))
            for name, sig in clean.items()
        }

        meta = FaultMeta(
            fault_id=self.fault_id,
            label=self.name,
            severity=s,
            onset_mode=onset,
            onset_time_s=onset_time_s,
            seed=int(seed),
            affected_channels=(channel,),
            defect=defect,
            params={k: merged[k] for k in merged},
            healthy_rms=healthy_rms,
            rng_tags=(),
        )
        return out, meta

