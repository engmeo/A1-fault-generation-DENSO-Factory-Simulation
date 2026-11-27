"""Sensor noise model (docs/assumptions.md, B.6).

Noise on each channel is additive white Gaussian with a configurable SNR (dB,
defined against the RMS of the clean signal).  The noise is *independent of the
physics* -- the machine dynamics are generated separately in ``dynamics.py``
and noise is layered on top here.

Determinism (docs/architecture.md section 7): every stochastic component
derives its own child generator from one global integer seed,

    rng = np.random.default_rng(seed XOR crc32(tag))

so the same seed, tag and NumPy version reproduce identical draws.
"""

from __future__ import annotations

import zlib

import numpy as np


def child_rng(seed: int, tag: str) -> np.random.Generator:
    """Stable, process-independent child generator ``seed ^ crc32(tag)``."""
    tag_hash = zlib.crc32(tag.encode("utf-8"))
    return np.random.default_rng((int(seed) ^ tag_hash) & 0xFFFFFFFF)


def awgn_std_from_snr(signal: np.ndarray, snr_db: float) -> float:
    """Noise sigma [same unit as signal] for the given SNR (dB).

    SNR is defined as 20*log10(rms_clean / sigma_noise), i.e.
    sigma_noise = rms_clean / 10**(snr_db/20).
    Falls back to the peak amplitude if the signal is an all-zero flat line.
    """
    arr = np.asarray(signal, dtype=float)
    rms = float(np.sqrt(np.mean(arr**2)))
    if rms <= 0.0 or not np.isfinite(rms):
        rms = float(np.max(np.abs(arr))) if arr.size else 1.0
        if rms <= 0.0:
            rms = 1.0
    return rms / (10.0 ** (snr_db / 20.0))


def add_awgn(
    signal: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    noise_std: float | None = None,
) -> np.ndarray:
    """Return ``signal + N(0, sigma)`` with ``sigma`` from the SNR (or given).

    ``rng`` must be an ``np.random.Generator`` (see :func:`child_rng`).  The
    clean signal itself is never modified.
    """
    arr = np.asarray(signal, dtype=float)
    if noise_std is None:
        noise_std = awgn_std_from_snr(arr, snr_db)
    return arr + rng.normal(0.0, float(noise_std), size=arr.shape)


def quantize_signal(signal: np.ndarray, bits: int | None) -> np.ndarray:
    """Optional uniform quantisation to ``2**bits`` levels over the signal span."""
    arr = np.asarray(signal, dtype=float)
    if not bits or int(bits) <= 0:
        return arr.copy()
    levels = float(2 ** int(bits))
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo <= 0.0:
        return arr.copy()
    q = np.round((arr - lo) / (hi - lo) * (levels - 1.0)) / (levels - 1.0)
    return lo + q * (hi - lo)


def saturate_signal(signal: np.ndarray, lo: float | None, hi: float | None) -> np.ndarray:
    """Clip the measured signal to the physical transducer range [lo, hi]."""
    arr = np.asarray(signal, dtype=float).copy()
    if lo is not None:
        arr = np.maximum(arr, float(lo))
    if hi is not None:
        arr = np.minimum(arr, float(hi))
    return arr