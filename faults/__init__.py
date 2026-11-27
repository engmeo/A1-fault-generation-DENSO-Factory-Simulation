"""A1 -- Phase 2A: mechanism-based fault injection (F1 bearing degradation).
Public interface (docs/architecture.md section 3.2, section 5)::
    from faults import BearingDegradationModel, FaultMeta
    model = BearingDegradationModel()
    faulted_clean, meta = model.apply(clean, times, eq, params, duration_s,
                                      seed, machine)
    record = sensors.measure(faulted_clean, duration_s=duration_s)
Every fault is a *mechanism* (docs/fault_taxonomy.md), never arbitrary noise;
``severity == 0`` reproduces the healthy clean signals exactly.  F2-F5 will be
added behind the same ``FaultModel.apply`` interface in later phases.
"""
from .base import (
    FaultError,
    FaultMeta,
    FaultModel,
    severity_trajectory,
    validate_severity,
)
from .bearing import BearingDegradationModel, defect_frequencies_hz
from .misalignment import ShaftMisalignmentModel
from .overheating import OverheatingModel
from .sensor_drift import SensorDriftModel, drift_shape
from .intermittent import IntermittentMechanicalModel
__version__ = "2.3.0"
__all__ = [
    "BearingDegradationModel",
    "FaultError",
    "FaultMeta",
    "FaultModel",
    "OverheatingModel",
    "SensorDriftModel",
    "ShaftMisalignmentModel",
    "IntermittentMechanicalModel",
    "defect_frequencies_hz",
    "drift_shape",
    "severity_trajectory",
    "validate_severity",
    "__version__",
]