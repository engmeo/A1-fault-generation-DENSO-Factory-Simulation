"""F1 -- Bearing degradation (docs/fault_taxonomy.md, section F1).

Mechanism
---------
Rolling-contact fatigue -> flaking / spalling on one defect site.  Every time a
rolling element crosses the defect it is struck, exciting the bearing / housing
structural resonance: a short broadband decaying-ringing acceleration burst.
Bursts recur at the kinematic defect frequency (A.4) -- BPFO (outer race), BPFI
(inner race) or BSF (ball); the inner-race defect is additionally
amplitude-modulated at the shaft frequency by the load zone.  Increasing
damage also raises rolling friction: the motor delivers a bit more torque and
therefore current (A.1), and the extra dissipation slowly warms the housing
(A.3).  Shaft speed is assumed controlled, hence unchanged.

Manifestation (per the taxonomy)
--------------------------------
* vibration (primary): impulsive bursts @ BPFO/BPFI/BSF, elevated band energy,
  RMS up, kurtosis peaks in the early/mid stage and relaxes as the strike rate
  saturates and the broadband noise floor overtakes the burst component;
* torque / current (secondary, small): slow mean rise + slight ripple from the
  impact-friction coupling, low-passed by rotor inertia (A.2);
* temperature (secondary, slow): first-order thermal response to the extra
  dissipation (linear superposition of a perturbative heat balance on top of
  the untouched healthy warm-up curve);
* speed: unchanged (controlled).

Mechanism components -- all seeded, fully deterministic:
    crossings   renewal process; rolling-element slip jitter on the period
    strikes     per-crossing Bernoulli(rate_slope * s)  (sparse at low severity)
    burst       exp-decay * sin(2*pi*f_res) resonance kernel at each strike
    floor       white noise filtered by the same resonance band (dense
                overlapping micro-impacts), envelope = s**broadband_exp
    friction    Delta_tau(s) = friction_gain * tau_eq * s  -> torque/current/heat

Limitations (taxonomy section F1): impulses are synthesized ringing bursts at
one lumped resonance band, one defect site per sample, inner-race load-zone AM
is approximate, and degradation-time physics is compressed (B.8).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import FaultError, FaultMeta, FaultModel, severity_trajectory
from simulator.noise import child_rng

__all__ = ["BearingDegradationModel", "defect_frequencies_hz"]

# Kinematic defect frequencies for the default MVP bearing geometry
# (8 balls, 39 mm pitch, 7.5 mm ball, 15 deg contact angle).
DEFAULT_GEOMETRY: dict[str, float] = {
    "n": 8.0,
    "pitch_dia_mm": 39.0,
    "element_dia_mm": 7.5,
    "contact_angle_deg": 15.0,
}

DEFAULT_PARAMS: dict[str, Any] = {
    "severity": 0.6,              # s_bearing in [0, 1] (0 = healthy)
    "defect_site": "outer",       # outer | inner | ball
    "geometry": dict(DEFAULT_GEOMETRY),
    # ---- onset behaviour (taxonomy F1, section 0) --------------------------
    "onset": "gradual",           # gradual | instantaneous
    "onset_time_s": 10.0,         # onset time inside the sample [s]
    "ramp_duration_s": 25.0,      # incipient ramp 0 -> target, then hold [s]
    # ---- structural response of the impact-excited housing (A.5, group B) --
    "resonance_hz": 2400.0,       # resonant band centre [Hz]
    "resonance_damping": 0.18,    # -> band width of the broadcast floor
    "impulse_decay_s": 0.004,     # decaying-ringing burst length [s]
    "impulse_factor": 9.0,        # peak burst amp = factor * s^exp * rms_healthy
    "impulse_exp": 1.0,           # severity power on burst amplitude
    "rate_slope": 1.4,            # strike probability per crossing = min(1, s*rate_slope)
    "slip_jitter": 0.012,         # rolling-element slip: rel. std of the period
    "mod_depth": 0.7,             # inner-race load-zone AM depth (0 = off)
    "broadband_factor": 0.30,     # band floor sigma = factor * rms_healthy at s=1
    "broadband_exp": 2.3,         # severity power on the floor envelope
    # ---- secondary mechanism coupling (A.1, A.2, A.3; 'small' by design) ----
    "friction_gain": 0.12,        # extra rolling friction per severity, frac of tau_eq
    "ripple_gain": 0.20,          # impact-friction ripple, frac of Delta_tau
    "inertia_smooth_s": 0.15,     # rotor-inertia smoothing time constant [s]
    "heat_gain": 1.0,             # multiplier on the extra dissipation Q_extra
    "motor": {                    # fallback constants when no MachineModel is given
        "kt_nm_per_a": 1.2,
        "i_noload_a": 1.6,
        "thermal_cap_j_per_k": 4000.0,
    },
}
def defect_frequencies_hz(
    n: float,
    pitch_dia_mm: float,
    element_dia_mm: float,
    contact_angle_deg: float,
    f_shaft_hz: float,
) -> dict[str, float]:
    """Kinematic bearing defect frequencies (docs/assumptions.md A.4)."""
    phi = math.radians(float(contact_angle_deg))
    ratio = (float(element_dia_mm) / float(pitch_dia_mm)) * math.cos(phi)
    fr = float(f_shaft_hz)
    return {
        "bpfo_hz": (float(n) / 2.0) * fr * (1.0 - ratio),
        "bpfi_hz": (float(n) / 2.0) * fr * (1.0 + ratio),
        "bsf_hz": (float(pitch_dia_mm) / (2.0 * float(element_dia_mm))) * fr
                  * (1.0 - ratio ** 2),
        "ftf_hz": (fr / 2.0) * (1.0 - ratio),
    }


def _fs(times: np.ndarray) -> float:
    """Recover the sampling rate [Hz] from a time grid."""
    n = len(times)
    span = float(times[-1] - times[0])
    if not (n > 1 and span > 0.0):
        raise FaultError("time grid must be a monotonically increasing 1-D grid")
    return (n - 1) / span


def _ring_kernel(fs: float, decay_s: float, f_res: float, n: int,
                 unit_peak: bool = False) -> np.ndarray:
    """Decaying-ringing resonance kernel ``exp(-t/tau) * sin(2*pi*f_res*t)``."""
    k_len = max(4, min(int(n), int(round(6.0 * decay_s * fs))))
    tk = np.arange(k_len) / float(fs)
    kernel = np.exp(-tk / float(decay_s)) * np.sin(2.0 * math.pi * f_res * tk)
    if unit_peak:
        peak = float(np.max(np.abs(kernel)))
        return kernel / (peak if peak > 1e-12 else 1.0)
    norm = float(np.sqrt(np.sum(kernel ** 2)))
    return kernel / (norm if norm > 1e-12 else 1.0)


def _lowpass_kernel(fs: float, tau_s: float) -> np.ndarray:
    """Unit-gain exponential smoothing kernel (rotor-inertia low-pass, A.2)."""
    k_len = max(3, int(round(6.0 * tau_s * fs)))
    k = np.exp(-np.arange(k_len, dtype=float) / (max(tau_s, 1e-6) * fs))
    return k / float(np.sum(k))


class BearingDegradationModel(FaultModel):
    """F1 -- bearing degradation (docs/fault_taxonomy.md, section F1).

    ``apply`` composes the mechanism documented in the module docstring:
    crossings -> strikes -> ringing bursts + resonance-band floor on
    vibration; friction torque -> current (A.1, low-passed by rotor inertia,
    A.2); extra dissipation -> first-order temperature rise (A.3).  Speed is
    untouched (controlled).  All stochastic pieces derive child RNGs from
    ``seed`` via :func:`simulator.noise.child_rng` and are bit-reproducible;
    ``severity == 0`` reproduces the healthy clean signals exactly.
    """

    fault_id = "F1"
    name = "bearing_degradation"
    affected_channels = ("vibration", "torque", "current", "temperature")
    DEFAULT_PARAMS = DEFAULT_PARAMS

    SITE_KEYS = {"outer": "bpfo_hz", "inner": "bpfi_hz", "ball": "bsf_hz"}
    _RNG_TAGS = ("f1_crossings", "f1_strikes", "f1_floor", "f1_am_phase",
                 "f1_ripple")

    def apply(self, clean, times, eq, params=None, duration_s=None, seed=0,
              machine=None):
        p = self.resolve_params(params)
        site = str(p["defect_site"]).lower()
        if site not in self.SITE_KEYS:
            raise FaultError(
                f"unknown defect_site {p['defect_site']!r} "
                f"(expected one of {sorted(self.SITE_KEYS)})"
            )

        out = {key: np.array(val, dtype=float, copy=True)
               for key, val in clean.items()}

        t_v = np.asarray(times["vibration"], dtype=float)
        t_t = np.asarray(times["torque"], dtype=float)
        t_th = np.asarray(times["temperature"], dtype=float)
        fs_v, fs_t, fs_th = _fs(t_v), _fs(t_t), _fs(t_th)
        n_v = len(t_v)

        geo = p["geometry"]
        freqs = defect_frequencies_hz(
            geo["n"], geo["pitch_dia_mm"], geo["element_dia_mm"],
            geo["contact_angle_deg"], eq.f_shaft,
        )
        f_defect = freqs[self.SITE_KEYS[site]]
        if f_defect <= 0.0:
            raise FaultError("defect frequency is non-positive; check geometry")
        if not 0.0 < p["resonance_hz"] < 0.5 * fs_v:
            raise FaultError(
                f"resonance_hz {p['resonance_hz']!r} must lie inside "
                f"(0, fs_v/2={0.5 * fs_v:g}) for a valid ringing band"
            )

        # ---- in-sample severity trajectory s(tau) on each channel grid ----
        s_v = severity_trajectory(t_v, p["severity"], p["onset"],
                                  p["onset_time_s"], p["ramp_duration_s"])
        s_t = severity_trajectory(t_t, p["severity"], p["onset"],
                                  p["onset_time_s"], p["ramp_duration_s"])
        s_th = severity_trajectory(t_th, p["severity"], p["onset"],
                                   p["onset_time_s"], p["ramp_duration_s"])

        vib_clean = out["vibration"]
        rms_v = float(np.sqrt(np.mean(vib_clean ** 2)))
        if not np.isfinite(rms_v) or rms_v <= 0.0:
            rms_v = 1.0

        # ==================================================================
        # 1. Impact bursts: crossings (renewal w/ slip) -> Bernoulli strikes
        #    -> decaying-ringing resonance kernel.  Bursts are sparse at low
        #    severity (early pitting) and saturate the rate at high severity.
        # ==================================================================
        rng_cross = child_rng(seed, self._RNG_TAGS[0])
        rng_strike = child_rng(seed, self._RNG_TAGS[1])
        kernel = _ring_kernel(fs_v, p["impulse_decay_s"], p["resonance_hz"],
                              n_v, unit_peak=True)
        vib_fault = np.zeros(n_v)

        period = 1.0 / f_defect
        t_cross = float(rng_cross.uniform(0.0, period))
        while t_cross < float(t_v[-1]) + 1.0 / fs_v:
            idx = int(round(t_cross * fs_v))
            if 0 <= idx < n_v:
                s_loc = float(s_v[idx])
                p_strike = min(1.0, s_loc * float(p["rate_slope"]))
                if p_strike > 0.0 and rng_strike.random() < p_strike:
                    amp = p["impulse_factor"] * (s_loc ** p["impulse_exp"]) * rms_v
                    hi = min(n_v, idx + len(kernel))
                    vib_fault[idx:hi] += amp * kernel[:hi - idx]
            dt = period * (1.0 + float(p["slip_jitter"])
                           * rng_cross.standard_normal())
            t_cross += max(dt, 1.0 / fs_v)

        # ==================================================================
        # 2. Broadband floor: white noise filtered through the same
        #    resonance band (dense overlapping micro-impacts), envelope
        #    sigma(t) = broadband_factor * rms * s(tau)^broadband_exp.
        # ==================================================================
        rng_floor = child_rng(seed, self._RNG_TAGS[2])
        white = rng_floor.standard_normal(n_v)
        band_kernel = _ring_kernel(fs_v, p["impulse_decay_s"],
                                   p["resonance_hz"], n_v, unit_peak=False)
        floor = np.convolve(white, band_kernel, mode="same")
        vib_fault += floor * (p["broadband_factor"] * rms_v
                              * (s_v ** p["broadband_exp"]))

        # Inner-race load zone: amplitude modulation at the shaft frequency
        # (approximate, taxonomy F1).
        if site == "inner" and float(p["mod_depth"]) > 0.0:
            phase = float(child_rng(seed, self._RNG_TAGS[3]).uniform(
                0.0, 2.0 * math.pi))
            vib_fault *= 1.0 + (p["mod_depth"] * s_v
                                * np.sin(2.0 * math.pi * eq.f_shaft * t_v
                                         + phase))
        vib_clean += vib_fault

        # ==================================================================
        # 3. Friction coupling: Delta_tau = friction_gain * tau_eq * s,
        #    low-passed by rotor inertia (A.2); impact-friction ripple adds a
        #    small fluctuation around the mean (A.1).  Current follows via
        #    I = tau / kt + I_noload.  Speed is NOT touched (controlled).
        # ==================================================================
        kt = (machine.params["kt_nm_per_a"] if machine is not None
              else p["motor"]["kt_nm_per_a"])
        delta = p["friction_gain"] * float(eq.tau_elec) * s_t
        delta = np.convolve(delta, _lowpass_kernel(fs_t, p["inertia_smooth_s"]),
                            mode="same")

        rng_ripple = child_rng(seed, self._RNG_TAGS[4])
        white_t = rng_ripple.standard_normal(len(t_t))
        smooth_t = np.convolve(
            white_t, _lowpass_kernel(fs_t, max(p["inertia_smooth_s"], 0.02)),
            mode="same",
        )
        ripple = p["ripple_gain"] * delta * smooth_t
        out["torque"] += delta + ripple
        out["current"] += (delta + ripple) / float(kt)

        # ==================================================================
        # 4. Thermal coupling (A.3): extra dissipation Q_extra = Delta_tau *
        #    omega heats the bearing; perturbative first-order balance on top
        #    of the untouched healthy warm-up curve.
        # ==================================================================
        c_therm = float(p["motor"]["thermal_cap_j_per_k"])
        tau_th = float(eq.thermal_time_constant)
        h_a = c_therm / tau_th if tau_th > 0.0 else 1.0
        q_extra = np.interp(t_th, t_t, delta) * float(eq.omega) * p["heat_gain"]
        t_fault = np.zeros(len(t_th))
        dt_th = 1.0 / fs_th
        for k in range(len(t_th) - 1):
            t_fault[k + 1] = t_fault[k] + dt_th * (
                q_extra[k] - h_a * t_fault[k]) / c_therm
        out["temperature"] += t_fault

        meta = FaultMeta(
            fault_id=self.fault_id,
            label=self.name,
            severity=float(p["severity"]),
            onset_mode=str(p["onset"]),
            onset_time_s=float(p["onset_time_s"]),
            seed=int(seed),
            affected_channels=tuple(self.affected_channels),
            defect={
                "site": site,
                "f_shaft_hz": float(eq.f_shaft),
                "f_defect_hz": float(f_defect),
                "f_resonance_hz": float(p["resonance_hz"]),
                **{k: float(v) for k, v in freqs.items()},
            },
            params=p,
            healthy_rms={"vibration": rms_v},
            rng_tags=tuple(self._RNG_TAGS),
        )
        return out, meta