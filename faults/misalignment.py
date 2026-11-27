"""F2 -- Shaft misalignment (docs/fault_taxonomy.md, section F2).

Mechanism
---------
Angular and/or parallel misalignment at the motor<->load coupling makes the
force path non-coaxial: the coupling transmits reaction forces and bending
moments that *rotate with the shaft* (A.5).  The response is strong periodic
forcing at 1x, 2x and (rolling off) higher harmonics of the shaft frequency in
the radial vibration.  Because torque must pass through the misaligned
geometry the motor load rises slightly (mean torque/current up, A.1/A.2) and
the coupling flexing adds a mild extra dissipation that slowly warms the
housing (A.3).  Shaft speed is assumed controlled, hence unchanged.

Manifestation (per the taxonomy)
--------------------------------
* vibration (primary): elevated 1x, 2x, ... shaft harmonics; the 2x/1x ratio
  reacts to the angular-vs-parallel mix (knob, group B);
* torque / current (secondary, small): mean rise + ripple at 1x/2x;
* temperature (secondary, mild, slow): first-order thermal response;
* speed: unchanged (controlled).

Severity ``s_misalign in [0,1]`` scales the alignment error (parallel offset
and angular error); the aggregate scales the harmonic gains.  The fault is
persistent / quasi-stationary within a sample -- no self-progression.  Default
onset is instantaneous (assembly/maintenance event); a gradual ramp is
available for coupling-loosening scenarios.

Mechanism components -- all seeded, fully deterministic in amplitude:
    forcing     sum_k a_k * sin(2*pi*k*f_r*t + phi_k),  a_1 = vib_gain *
                s^vib_exp * (omega/omega_ref)^speed_exp * rms_healthy,
                a_k = a_1 * ratio_21_eff * (2/k)^rolloff   (k >= 2)
    phases      phi_k from the child RNG (the only stochastic part)
    friction    Delta_tau(s) = load_gain * tau_eq * s   -> mean torque/current
    ripple      ripple_gain * Delta_tau at 1x/2x (torque through the
                misaligned geometry)  -> current via A.1
    thermal     Q_extra = heat_gain * Delta_tau * omega -> first-order (A.3)

Limitations (taxonomy section F2): forcing is injected as harmonic shaking at
the coupling point, not derived from multipart rotordynamics (B.4); no full
coupling model; omega^2 scaling is an approximation; cross-channel phase
relationships are heuristic.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import FaultError, FaultMeta, FaultModel, severity_trajectory
from simulator.noise import child_rng

__all__ = ["ShaftMisalignmentModel"]

DEFAULT_PARAMS: dict[str, Any] = {
    "severity": 0.6,               # s_misalign in [0, 1] (0 = healthy)
    "misalign_type": "mixed",      # parallel | angular | mixed
    "mix_angular": 0.5,            # angular weight when type == "mixed"
    "geometry": {                  # alignment error scale at severity = 1
        "offset_um": 200.0,        # parallel offset [um]
        "angle_mrad": 4.0,         # angular error [mrad]
    },
    "speed_exp": 2.0,              # forcing ~ omega**speed_exp (A.5, group B)
    "omega_ref_rad_s": 2.0 * math.pi * 1450.0 / 60.0,  # rated-speed reference
    "vib_gain": 0.55,              # 1x amplitude = gain * s^vib_exp *
                                   # speed_factor * rms_healthy_vibration
    "vib_exp": 1.0,                # severity power on the harmonic gains
    "harmonics": 6,                # injected shaft harmonics k = 1..N
    "ratio_21_parallel": 1.8,      # parallel offset -> 2x dominant (knob, B)
    "ratio_21_angular": 0.5,       # angular error  -> 1x dominant (knob, B)
    "harmonic_rolloff": 1.6,       # decay of k >= 3 harmonics
    # ---- secondary mechanism coupling (A.1, A.2, A.3; 'small' by design) --
    "load_gain": 0.10,             # Delta_tau = load_gain * tau_eq * s
    "ripple_gain": 0.35,           # torque ripple (1x/2x), frac of Delta_tau
    "heat_gain": 0.6,              # multiplier on the extra dissipation
    "motor": {                     # fallback constants when no MachineModel
        "kt_nm_per_a": 1.2,
        "thermal_cap_j_per_k": 4000.0,
    },
    # ---- onset behaviour (taxonomy F2, section 0) -------------------------
    "onset": "instantaneous",      # instantaneous | gradual
    "onset_time_s": 0.0,           # onset time inside the sample [s]
    "ramp_duration_s": 0.0,        # gradual ramp 0 -> target [s]
}


def _fs(times: np.ndarray) -> float:
    """Recover the sampling rate [Hz] from a time grid."""
    n = len(times)
    span = float(times[-1] - times[0])
    if not (n > 1 and span > 0.0):
        raise FaultError("time grid must be a monotonically increasing 1-D grid")
    return (n - 1) / span


def _lowpass_kernel(fs: float, tau_s: float) -> np.ndarray:
    """Unit-gain exponential smoothing kernel (rotor-inertia low-pass, A.2)."""
    k_len = max(3, int(round(6.0 * tau_s * fs)))
    k = np.exp(-np.arange(k_len, dtype=float) / (max(tau_s, 1e-6) * fs))
    return k / float(np.sum(k))


class ShaftMisalignmentModel(FaultModel):
    """F2 -- shaft misalignment (docs/fault_taxonomy.md, section F2).

    ``apply`` composes the mechanism documented in the module docstring:
    shaft-locked harmonic forcing (1x/2x/... at f_r, A.5) on vibration;
    misaligned-geometry torque transfer -> mean torque + 1x/2x ripple ->
    current (A.1); coupling-flexing dissipation -> slow temperature rise
    (A.3).  Speed is untouched (controlled).  Amplitudes are deterministic
    functions of severity/speed; only the harmonic phases are stochastic and
    derive from ``seed`` via :func:`simulator.noise.child_rng`, so the same
    (params, seed) is bit-reproducible and ``severity == 0`` reproduces the
    healthy clean signals exactly.
    """

    fault_id = "F2"
    name = "shaft_misalignment"
    affected_channels = ("vibration", "torque", "current", "temperature")
    DEFAULT_PARAMS = DEFAULT_PARAMS

    TYPES = ("parallel", "angular", "mixed")
    _RNG_TAGS = ("f2_phases",)

    def apply(self, clean, times, eq, params=None, duration_s=None, seed=0,
              machine=None):
        p = self.resolve_params(params)
        mtype = str(p["misalign_type"]).lower()
        if mtype not in self.TYPES:
            raise FaultError(
                f"unknown misalign_type {p['misalign_type']!r} "
                f"(expected one of {self.TYPES})"
            )
        if float(p["speed_exp"]) < 0.0:
            raise FaultError("speed_exp must be >= 0")
        if int(p["harmonics"]) < 1:
            raise FaultError("harmonics must be >= 1")
        if eq.f_shaft <= 0.0:
            raise FaultError("shaft frequency must be positive")
        fs_v = _fs(np.asarray(times["vibration"], dtype=float))
        if int(p["harmonics"]) * eq.f_shaft >= 0.5 * fs_v:
            raise FaultError(
                "highest injected harmonic exceeds the Nyquist limit of the "
                "vibration channel; reduce 'harmonics' or 'f_shaft'"
            )

        out = {key: np.array(val, dtype=float, copy=True)
               for key, val in clean.items()}

        t_v = np.asarray(times["vibration"], dtype=float)
        t_t = np.asarray(times["torque"], dtype=float)
        t_th = np.asarray(times["temperature"], dtype=float)
        fs_t, fs_th = _fs(t_t), _fs(t_th)

        # ---- in-sample severity trajectory s(tau) on each channel grid ----
        s_v = severity_trajectory(t_v, p["severity"], p["onset"],
                                  p["onset_time_s"], p["ramp_duration_s"])
        s_t = severity_trajectory(t_t, p["severity"], p["onset"],
                                  p["onset_time_s"], p["ramp_duration_s"])
        s_th = severity_trajectory(t_th, p["severity"], p["onset"],
                                   p["onset_time_s"], p["ramp_duration_s"])
        # normalized trajectory u(tau) in [0, 1] (1 once the target is held)
        s_target = float(p["severity"])
        u_v = s_v / s_target if s_target > 0.0 else np.zeros_like(s_v)
        u_t = s_t / s_target if s_target > 0.0 else np.zeros_like(s_t)

        rms_v = float(np.sqrt(np.mean(out["vibration"] ** 2)))
        if not np.isfinite(rms_v) or rms_v <= 0.0:
            rms_v = 1.0

        # ==================================================================
        # 1. Shaft-locked forcing (A.5): a_1 = vib_gain * s^vib_exp *
        #    (omega/omega_ref)^speed_exp * rms_healthy; 2x/1x ratio from the
        #    angular-vs-parallel mix; k >= 3 harmonics roll off.
        # ==================================================================
        if mtype == "parallel":
            w_ang = 0.0
        elif mtype == "angular":
            w_ang = 1.0
        else:
            w_ang = min(max(float(p["mix_angular"]), 0.0), 1.0)
        r21_eff = ((1.0 - w_ang) * p["ratio_21_parallel"]
                   + w_ang * p["ratio_21_angular"])

        speed_factor = (float(eq.omega) / p["omega_ref_rad_s"]) ** p["speed_exp"]
        n_harm = int(p["harmonics"])
        a_base = np.empty(n_harm)
        a_base[0] = (p["vib_gain"] * (s_target ** p["vib_exp"])
                     * speed_factor * rms_v)
        for k in range(2, n_harm + 1):
            a_base[k - 1] = (a_base[0] * r21_eff
                             * (2.0 / k) ** p["harmonic_rolloff"])

        phases = child_rng(seed, self._RNG_TAGS[0]).uniform(
            0.0, 2.0 * math.pi, size=n_harm)

        vib_fault = np.zeros(len(t_v))
        for k in range(1, n_harm + 1):
            vib_fault += (a_base[k - 1] * u_v) * np.sin(
                2.0 * math.pi * k * eq.f_shaft * t_v + phases[k - 1])
        out["vibration"] += vib_fault

        # ==================================================================
        # 2. Torque through the misaligned geometry: mean rise
        #    Delta_tau = load_gain * tau_eq * s (slight, A.2) plus a small
        #    1x/2x ripple; current follows via I = tau/kt + I_noload (A.1).
        # ==================================================================
        kt = (machine.params["kt_nm_per_a"] if machine is not None
              else p["motor"]["kt_nm_per_a"])
        delta = p["load_gain"] * float(eq.tau_elec) * s_t
        delta = np.convolve(delta, _lowpass_kernel(fs_t, 0.15), mode="same")
        ripple_1x = np.sin(2.0 * math.pi * eq.f_shaft * t_t + phases[0])
        if n_harm >= 2:
            ripple_2x = r21_eff * 0.5 * np.sin(
                4.0 * math.pi * eq.f_shaft * t_t + phases[1])
        else:
            ripple_2x = 0.0
        ripple = p["ripple_gain"] * delta * (ripple_1x + ripple_2x)
        out["torque"] += delta + ripple
        out["current"] += (delta + ripple) / float(kt)

        # ==================================================================
        # 3. Thermal coupling (A.3): coupling-flexing extra dissipation
        #    Q_extra = heat_gain * Delta_tau * omega; perturbative
        #    first-order balance on top of the untouched warm-up curve.
        # ==================================================================
        c_therm = float(p["motor"]["thermal_cap_j_per_k"])
        tau_th_eq = float(eq.thermal_time_constant)
        h_a = c_therm / tau_th_eq if tau_th_eq > 0.0 else 1.0
        q_extra = (np.interp(t_th, t_t, delta) * float(eq.omega)
                   * p["heat_gain"])
        t_fault = np.zeros(len(t_th))
        dt_th = 1.0 / fs_th
        for k in range(len(t_th) - 1):
            t_fault[k + 1] = t_fault[k] + dt_th * (
                q_extra[k] - h_a * t_fault[k]) / c_therm
        out["temperature"] += t_fault

        meta = FaultMeta(
            fault_id=self.fault_id,
            label=self.name,
            severity=s_target,
            onset_mode=str(p["onset"]),
            onset_time_s=float(p["onset_time_s"]),
            seed=int(seed),
            affected_channels=tuple(self.affected_channels),
            defect={
                "misalign_type": mtype,
                "mix_angular": float(w_ang),
                "ratio_21_effective": float(r21_eff),
                "f_shaft_hz": float(eq.f_shaft),
                "harmonics_hz": [k * eq.f_shaft for k in range(1, n_harm + 1)],
                "harmonic_amplitudes": [float(v) for v in a_base],
                "speed_factor": float(speed_factor),
                "omega_rad_s": float(eq.omega),
                "speed_exp": float(p["speed_exp"]),
            },
            params=p,
            healthy_rms={"vibration": rms_v},
            rng_tags=tuple(self._RNG_TAGS),
        )
        return out, meta

