"""A1 -- Phase 1: normal-machine simulator.

Generates healthy sensor recordings for a motor-driven industrial assembly
machine using coupled, interpretable, parameterised physics equations (see
``docs/assumptions.md`` section A and ``docs/architecture.md`` section 3.1).

Typical use::

    machine   = MachineModel(config["machine"])
    sensors   = SensorModel(config["sensors"], seed=seed)
    dynamics  = DynamicsModel(machine, config["dynamics"], sensor_fs=sensors.fs)
    eq        = machine.equilibrium(speed_rpm, load_nm)
    clean, t  = dynamics.generate(eq, duration_s, seed=seed)
    record    = sensors.measure(clean, duration_s=duration_s)
    frame     = record.to_frame(operating_point="1450rpm_12Nm")
"""

from .dynamics import DEFAULT_DYNAMICS_PARAMS, DynamicsModel
from .machine import DEFAULT_MACHINE_PARAMS, Equilibrium, MachineModel
from .noise import add_awgn, child_rng, quantize_signal, saturate_signal
from .sensors import CHANNELS, SensorModel, SensorRecord, SensorSpec

__version__ = "1.0.0"

__all__ = [
    "CHANNELS",
    "DEFAULT_DYNAMICS_PARAMS",
    "DEFAULT_MACHINE_PARAMS",
    "DynamicsModel",
    "Equilibrium",
    "MachineModel",
    "SensorModel",
    "SensorRecord",
    "SensorSpec",
    "add_awgn",
    "child_rng",
    "quantize_signal",
    "saturate_signal",
    "__version__",
]