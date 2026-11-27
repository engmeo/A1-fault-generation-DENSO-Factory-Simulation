"""Sensor chain: native sampling, units, quantization/saturation, noise.

Divides the clean machine dynamics (``dynamics.py``) from the measurement
model: :class:`SensorModel` adds AWGN (``noise.py``, assumption B.6) and
optional quantisation / saturation per channel, then exposes a
:class:`SensorRecord` that can be exported as a unified wide Pandas frame:

    timestamp | speed | torque | current | temperature | vibration | operating_point

The wide frame is built on a shared *master* time grid (default: highest
sampling rate, i.e. the 10 kHz vibration channel) using zero-order hold
(step-hold) upsampling of the slower channels, so every row is a simultaneous
sample of all five sensors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .noise import add_awgn, child_rng, quantize_signal, saturate_signal

__all__ = ["CHANNELS", "SensorSpec", "SensorModel", "SensorRecord"]

CHANNELS: tuple[str, ...] = ("speed", "torque", "current", "temperature", "vibration")


@dataclass
class SensorSpec:
    """Per-channel measurement model."""

    fs: float                       # sampling rate [Hz]
    snr_db: float                   # additive-noise SNR [dB] (B.6)
    unit: str = ""                  # physical unit label
    min: float | None = None        # saturation floor
    max: float | None = None        # saturation ceil
    quantize_bits: int | None = None  # optional ADC bit depth (None = off)


@dataclass
class SensorRecord:
    """One healthy recording: per-channel arrays + their metadata."""

    channels: dict[str, np.ndarray]
    fs: dict[str, float]
    units: dict[str, str]
    meta: dict[str, Any] = field(default_factory=dict)

    def to_frame(
        self,
        master_fs: float | None = None,
        operating_point: str = "",
    ) -> pd.DataFrame:
        """Wide DataFrame on a common master time grid (zero-order hold).

        Columns: ``timestamp, speed, torque, current, temperature,
        vibration, operating_point``.  ``master_fs`` defaults to the fastest
        channel (10 kHz vibration), so slower channels are step-held up.
        """
        for name in CHANNELS:
            if name not in self.channels:
                raise ValueError(f"missing channel {name!r}")
        master = float(master_fs) if master_fs is not None else float(
            max(self.fs[name] for name in CHANNELS)
        )
        duration = float(self.meta.get("duration_s", 0.0))
        n_master = int(round(duration * master))
        t_master = np.arange(n_master) / master

        frame = pd.DataFrame({"timestamp": t_master})
        for name in CHANNELS:
            arr = np.asarray(self.channels[name], dtype=float)
            t_chan = np.arange(len(arr)) / float(self.fs[name])
            holder = np.searchsorted(t_chan, t_master, side="right") - 1
            holder = np.clip(holder, 0, len(arr) - 1)
            frame[name] = arr[holder]
        frame["operating_point"] = str(operating_point)
        return frame

    def to_tall_frame(self, operating_point: str = "") -> pd.DataFrame:
        """Long-form table: timestamp, channel, value, operating_point."""
        rows: list[dict[str, Any]] = []
        for name in CHANNELS:
            arr = np.asarray(self.channels[name], dtype=float)
            t = np.arange(len(arr)) / float(self.fs[name])
            for i in range(len(arr)):
                rows.append(
                    {
                        "timestamp": t[i],
                        "channel": name,
                        "value": arr[i],
                        "operating_point": operating_point,
                    }
                )
        return pd.DataFrame(rows)


class SensorModel:
    """Adds measurement noise (and optional quantization/saturation) per channel."""

    def __init__(self, specs: dict[str, dict], seed: int = 0) -> None:
        self.seed = int(seed)
        self.specs: dict[str, SensorSpec] = {}
        for name, cfg in specs.items():
            if name not in CHANNELS:
                raise ValueError(f"unknown sensor channel {name!r}")
            extra = set(cfg) - {"fs", "snr_db", "unit", "min", "max", "quantize_bits"}
            if extra:
                raise ValueError(f"unexpected keys for {name!r}: {sorted(extra)}")
            self.specs[name] = SensorSpec(
                fs=float(cfg["fs"]),
                snr_db=float(cfg["snr_db"]),
                unit=str(cfg.get("unit", "")),
                min=None if cfg.get("min") is None else float(cfg["min"]),
                max=None if cfg.get("max") is None else float(cfg["max"]),
                quantize_bits=(
                    None if cfg.get("quantize_bits") is None else int(cfg["quantize_bits"])
                ),
            )
        missing = [n for n in CHANNELS if n not in self.specs]
        if missing:
            raise ValueError(f"missing sensor specs for: {missing}")

    @property
    def fs(self) -> dict[str, float]:
        return {name: spec.fs for name, spec in self.specs.items()}

    @property
    def units(self) -> dict[str, str]:
        return {name: spec.unit for name, spec in self.specs.items()}

    def measure(self, clean: dict[str, np.ndarray], duration_s: float) -> SensorRecord:
        """Apply the full measurement chain to the clean dynamics."""
        measured: dict[str, np.ndarray] = {}
        for name, spec in self.specs.items():
            sig = np.asarray(clean[name], dtype=float)
            rng = child_rng(self.seed, f"noise_{name}")
            y = add_awgn(sig, spec.snr_db, rng)
            if spec.quantize_bits is not None:
                y = quantize_signal(y, spec.quantize_bits)
            y = saturate_signal(y, spec.min, spec.max)
            measured[name] = y
        meta: dict[str, Any] = {
            "seed": self.seed,
            "duration_s": float(duration_s),
            "master_fs": max(self.fs.values()),
            "snr_db": {name: spec.snr_db for name, spec in self.specs.items()},
        }
        return SensorRecord(
            channels=measured,
            fs=self.fs,
            units=self.units,
            meta=meta,
        )