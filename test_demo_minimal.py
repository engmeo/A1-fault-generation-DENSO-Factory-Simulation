"""Test the demo's measure + plot path."""
import sys, os
sys.path.insert(0, r"c:\A1-fault-generation")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from faults import SensorDriftModel
from simulator.machine import MachineModel
from simulator.dynamics import DynamicsModel
from simulator.sensors import SensorModel

CONFIG = {
    "seed": 42, "duration_s": 60.0,
    "machine": {
        "rated_speed_rpm": 1450.0, "rated_current_a": 30.0, "inertia_kgm2": 0.05,
        "kt_nm_per_a": 1.2, "r_a_ohm": 0.4, "b_viscous_nms_per_rad": 0.02,
        "tau_coulomb_nm": 0.35, "i_noload_a": 1.6, "coup_loss_coeff": 0.004,
        "thermal": {"cap_j_per_k": 4000.0, "hA_w_per_k": 25.0, "ambient_c": 25.0},
        "operating_points": [{"rpm": 1200, "load_nm": 10.0}, {"rpm": 1450, "load_nm": 12.0}],
    },
    "dynamics": {
        "torque_ripple_1x": 0.015, "torque_ripple_2x": 0.006,
        "process_fluct_frac": 0.004, "speed_reg_frac": 0.0015,
        "speed_coupling": 0.5, "harmonics": 6, "ratio_21": 0.20,
        "harmonic_rolloff": 1.4, "vib_1x_coeff": 1.0e-4, "vib_load_exp": 0.5,
        "vib_ref_load_nm": 12.0, "vib_bb_frac": 0.16, "initial_temp_frac": 0.1,
    },
    "sensors": {
        "speed": {"fs": 100.0, "snr_db": 50.0, "unit": "rpm", "min": 0.0, "max": 3000.0},
        "torque": {"fs": 100.0, "snr_db": 50.0, "unit": "N*m", "min": 0.0, "max": 100.0},
        "current": {"fs": 100.0, "snr_db": 50.0, "unit": "A", "min": 0.0, "max": 100.0},
        "temperature": {"fs": 1.0, "snr_db": 50.0, "unit": "degC", "min": -40.0, "max": 150.0},
        "vibration": {"fs": 10000.0, "snr_db": 25.0, "unit": "m/s2", "min": -200.0, "max": 200.0},
    },
}

machine = MachineModel(CONFIG["machine"])
sensors = SensorModel(CONFIG["sensors"], seed=42)
dynamics = DynamicsModel(machine, CONFIG["dynamics"], sensor_fs=sensors.fs)
op = CONFIG["machine"]["operating_points"][1]
eq = machine.equilibrium(float(op["rpm"]), float(op["load_nm"]))
clean, times = dynamics.generate(eq, float(CONFIG["duration_s"]), seed=42)

print("Generating healthy record...")
record = sensors.measure(clean, duration_s=float(CONFIG["duration_s"]))
print("to_frame...")
healthy = record.to_frame(operating_point="op1")
print("healthy columns:", list(healthy.columns))
print("healthy shape:", healthy.shape)

print("Applying drift...")
model = SensorDriftModel(params={"channel": "speed", "family": "linear_ramp", "severity": 0.6, "sign": 1.0})
faulted, meta = model.apply(clean, times, eq, params=None, duration_s=60.0, seed=42)
print("Drift applied. Measuring...")
measured = sensors.measure(faulted, duration_s=60.0)
speed_frame = measured.to_frame(operating_point="op1")

print("Creating plot...")
plot_path = r"c:\A1-fault-generation\results\sensor_drift_comparison.png"
fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
t = healthy["timestamp"].to_numpy()
axes[0].plot(t, healthy["speed"].to_numpy(), label="healthy")
axes[0].plot(t, speed_frame["speed"].to_numpy(), label="drifted")
fig.tight_layout()
fig.savefig(plot_path, dpi=150)
plt.close(fig)
print("PNG saved to:", plot_path)
print("PNG exists:", os.path.exists(plot_path))
print("DONE")
