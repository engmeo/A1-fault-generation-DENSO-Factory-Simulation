"""F3 -- Overheating / cooling degradation (docs/fault_taxonomy.md, F3).

Mechanism
---------
Cooling capability degrades (blocked vents, worn fan, fouled heat exchanger,
reduced coolant flow) while heat generation stays ~ constant.  The lumped
thermal balance (A.3, B.5) with a degraded rejection conductance is

    C * dT/dt = Q_gen + dQ - eta_cool * hA * (T - T_amb)   eta_cool in (0,1]
    T(inf) = T_amb + (Q_gen + dQ) / (eta_cool * hA)
    tau'   = C / (eta_cool * hA)        (slower cooling than the healthy tau)

The severity parameter ``s_heat in [0,1]`` maps to the cooling-efficiency
factor ``eta_cool = 1 - s*(1 - eta_cool_min)`` (taxonomy example range
0.6-1.0) plus an optional extra dissipation ``dQ = q_gen_gain * s * Q_gen``
(partial clog raising internal friction).  Per the taxonomy, the MVP injects
a **step in eta_cool at a configurable onset time** and lets the first-order
thermal model shape the transient -- no hand-drawn temperature curves.  A
``gradual`` ramp of the degradation factor is available for slow fouling.

Implementation: the healthy curve stays untouched as the baseline; the fault
adds the solution of the *perturbation* system (exact superposition, the ODE
is linear in T):

    C * dTd/dt = dQ - (eta-1)*hA*(T_h - T_amb) - eta*hA*Td
    T_f = T_h + Td,   Td(t < onset) = 0

which converges exactly to the analytic new equilibrium
``Td(inf) = ((1-eta)*Q_gen + dQ) / (eta*hA)`` with time constant
``tau' = C/(eta*hA)``.  Fully deterministic -- F3 has no stochastic
component (sensor noise stays in ``simulator.sensors``).

Secondary coupling (taxonomy): hotter windings -> small efficiency loss ->
**weak** current increase (configurable, a few % at high severity, group B);
torque and speed are unchanged.

Limitations (taxonomy F3): single lumped node (B.5); no insulation-lifetime
model; the dI coupling is heuristic (group B); first-order only; constant
ambient.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import FaultError, FaultMeta, FaultModel, severity_trajectory

__all__ = ["OverheatingModel"]

DEFAULT_PARAMS: dict[str, Any] = {
    "severity": 0.6,               # s_heat in [0, 1] (0 = healthy)
    "eta_cool_min": 0.60,          # cooling efficiency at severity = 1
    "q_gen_gain": 0.05,            # extra dissipation dQ = gain*s*Q_gen (clog)
    "current_gain": 0.020,         # winding-efficiency penalty: dI = gain*s*I_eq
    "motor": {                     # fallback when no MachineModel is given
        "thermal_cap_j_per_k": 4000.0,
    },
    # ---- onset behaviour (taxonomy F3): step at onset time by default ----
    "onset": "instantaneous",      # instantaneous (step) | gradual (ramp)
    "onset_time_s": 0.0,           # step/ramp start inside the sample [s]
    "ramp_duration_s": 0.0,        # gradual ramp of the degradation [s]
}


def _fs(times: np.ndarray) -> float:
    """Recover the sampling rate [Hz] from a time grid."""
    n = len(times)
    span = float(times[-1] - times[0])
    if not (n > 1 and span > 0.0):
        raise FaultError("time grid must be a monotonically increasing 1-D grid")
    return (n - 1) / span


class OverheatingModel(FaultModel):
    """F3 -- overheating / cooling degradation (taxonomy section F3).

    ``apply`` integrates the perturbation of the degraded thermal balance on
    top of the untouched healthy temperature curve and adds the weak
    winding-efficiency current penalty.  Torque and speed are NOT touched.
    The mechanism is fully deterministic; the same (params, seed) is
    bit-reproducible and ``severity == 0`` reproduces the healthy clean
    signals exactly.
    """

    fault_id = "F3"
    name = "overheating"
    affected_channels = ("temperature", "current")
    DEFAULT_PARAMS = DEFAULT_PARAMS

    _RNG_TAGS = ()                  # fully deterministic mechanism

    def apply(self, clean, times, eq, params=None, duration_s=None, seed=0,
              machine=None):
        p = self.resolve_params(params)
        s = float(p["severity"])
        eta_min = float(p["eta_cool_min"])
        if not 0.0 < eta_min <= 1.0:
            raise FaultError("eta_cool_min must lie in (0, 1]")
        if float(p["q_gen_gain"]) < 0.0 or float(p["current_gain"]) < 0.0:
            raise FaultError("q_gen_gain and current_gain must be >= 0")
        if eq.q_gen <= 0.0 or eq.thermal_time_constant <= 0.0:
            raise FaultError("equilibrium heat generation and thermal time "
                             "constant must be positive")

        out = {key: np.array(val, dtype=float, copy=True)
               for key, val in clean.items()}

        t_th = np.asarray(times["temperature"], dtype=float)
        t_t = np.asarray(times["torque"], dtype=float)
        fs_th, fs_t = _fs(t_th), _fs(t_t)

        # ---- thermal constants: the healthy machine's own lumped node -----
        if machine is not None:
            c_th = float(machine.thermal["cap_j_per_k"])
            h_a = float(machine.thermal["hA_w_per_k"])
            t_amb = float(machine.thermal["ambient_c"])
        else:
            c_th = float(p["motor"]["thermal_cap_j_per_k"])
            h_a = c_th / float(eq.thermal_time_constant)
            t_amb = float(eq.temp_ambient)

        # ---- onset shape u(tau) in [0, 1]; eta(tau) = 1-(1-eta_eff)*u -----
        eta_eff = 1.0 - s * (1.0 - eta_min)
        u_th = severity_trajectory(t_th, 1.0, p["onset"], p["onset_time_s"],
                                   p["ramp_duration_s"])
        u_t = severity_trajectory(t_t, 1.0, p["onset"], p["onset_time_s"],
                                  p["ramp_duration_s"])
        eta_t = 1.0 - (1.0 - eta_eff) * u_th

        q_gen_eq = float(eq.q_gen)
        q_extra = float(p["q_gen_gain"]) * s * q_gen_eq * u_th  # clog friction
        t_h = out["temperature"]        # healthy curve, untouched baseline

        # ==================================================================
        # 1. Perturbative thermal integration (A.3): the degraded balance on
        #    top of the healthy curve.  Before onset u=0 -> eta=1, dQ=0 ->
        #    dTd/dt = 0 -> exact healthy preservation.
        # ==================================================================
        t_delta = np.zeros(len(t_th))
        dt_th = 1.0 / fs_th
        for k in range(len(t_th) - 1):
            source = q_extra[k] + (1.0 - eta_t[k]) * h_a * (t_h[k] - t_amb)
            t_delta[k + 1] = t_delta[k] + dt_th * (
                source - eta_t[k] * h_a * t_delta[k]) / c_th
        out["temperature"] = t_h + t_delta

        # ==================================================================
        # 2. Secondary coupling (weak, group B): hotter windings -> small
        #    efficiency loss -> weak current rise, scaled by the thermal
        #    progress.  Torque and speed are NOT touched (taxonomy F3).
        # ==================================================================
        t_delta_inf = (((1.0 - eta_eff) * q_gen_eq + float(p["q_gen_gain"]) * s
                        * q_gen_eq) / (eta_eff * h_a))
        progress = t_delta / max(t_delta_inf, 1e-9)
        delta_i = (float(p["current_gain"]) * s * float(eq.current)
                   * np.interp(t_t, t_th, np.clip(progress, 0.0, 1.5)))
        out["current"] += delta_i

        meta = FaultMeta(
            fault_id=self.fault_id,
            label=self.name,
            severity=s,
            onset_mode=str(p["onset"]),
            onset_time_s=float(p["onset_time_s"]),
            seed=int(seed),
            affected_channels=tuple(self.affected_channels),
            defect={
                "mechanism": "eta_cool_degradation",
                "eta_cool_effective": float(eta_eff),
                "hA_effective_w_per_k": float(eta_eff * h_a),
                "thermal_cap_j_per_k": c_th,
                "t_ambient_c": t_amb,
                "tau_th_healthy_s": c_th / h_a,
                "tau_th_effective_s": c_th / (eta_eff * h_a),
                "q_gen_healthy_w": q_gen_eq,
                "q_gen_extra_w": float(p["q_gen_gain"]) * s * q_gen_eq,
                "t_inf_healthy_c": float(eq.temp_equilibrium),
                "t_inf_faulted_c": t_amb + (q_gen_eq + float(p["q_gen_gain"])
                                            * s * q_gen_eq) / (eta_eff * h_a),
                "delta_t_steady_state_k": float(t_delta_inf),
                "current_penalty_frac": float(p["current_gain"]) * s,
            },
            params=p,
            healthy_rms={"temperature": float(np.sqrt(np.mean(t_h ** 2)))},
            rng_tags=tuple(self._RNG_TAGS),
        )
        return out, meta
