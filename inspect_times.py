from simulator.machine import MachineModel
from simulator.dynamics import DynamicsModel
from simulator.sensors import SensorModel

sensors = SensorModel({
    "speed": {"fs": 100.0, "snr_db": 50.0, "unit": "rpm", "min": 0.0, "max": 3000.0},
    "torque": {"fs": 100.0, "snr_db": 50.0, "unit": "N*m", "min": 0.0, "max": 100.0},
    "current": {"fs": 100.0, "snr_db": 50.0, "unit": "A", "min": 0.0, "max": 100.0},
    "temperature": {"fs": 1.0, "snr_db": 50.0, "unit": "degC", "min": -40.0, "max": 150.0},
    "vibration": {"fs": 10000.0, "snr_db": 25.0, "unit": "m/s2", "min": -200.0, "max": 200.0},
}, seed=42)

m = MachineModel({
    "rated_speed_rpm": 1450, "rated_current_a": 30, "inertia_kgm2": 0.05,
    "kt_nm_per_a": 1.2, "r_a_ohm": 0.4, "b_viscous_nms_per_rad": 0.02,
    "tau_coulomb_nm": 0.35, "i_noload_a": 1.6, "coup_loss_coeff": 0.004,
    "thermal": {"cap_j_per_k": 4000, "hA_w_per_k": 25, "ambient_c": 25},
    "operating_points": [{"rpm": 1450, "load_nm": 12}],
})
d = DynamicsModel(m, {
    "torque_ripple_1x": 0.015, "torque_ripple_2x": 0.006,
    "process_fluct_frac": 0.004, "speed_reg_frac": 0.0015,
    "speed_coupling": 0.5, "harmonics": 6, "ratio_21": 0.2,
    "harmonic_rolloff": 1.4, "vib_1x_coeff": 1e-4, "vib_load_exp": 0.5,
    "vib_ref_load_nm": 12, "vib_bb_frac": 0.16, "initial_temp_frac": 0.1,
}, sensor_fs=sensors.fs)
eq = m.equilibrium(1450, 12)
clean, times = d.generate(eq, 60.0, seed=42)
print("type:", type(times))
print("has iloc:", hasattr(times, "iloc"))
print("shape:", times.shape if hasattr(times, "shape") else "no shape")
print("len:", len(times))
print("first:", times[0])
print("last:", times[-1])