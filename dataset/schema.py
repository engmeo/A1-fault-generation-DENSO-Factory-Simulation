"""Phase 3 -- dataset schema, class registry, and synthetic-data limitations."""

from __future__ import annotations

CLASSES: tuple[str, ...] = (
    "healthy",
    "bearing_degradation",
    "shaft_misalignment",
    "overheating",
    "sensor_drift",
    "intermittent",
)

ALIASES: dict[str, str] = {
    "F1": "bearing_degradation",
    "F2": "shaft_misalignment",
    "F3": "overheating",
    "F4": "sensor_drift",
    "F5": "intermittent",
    "bearing": "bearing_degradation",
    "misalignment": "shaft_misalignment",
    "drift": "sensor_drift",
    "sensor-drift": "sensor_drift",
    "intermittent_mechanical": "intermittent",
    "intermittent_fault": "intermittent",
}

FAULT_IDS: dict[str, str] = {
    "healthy": "",
    "bearing_degradation": "F1",
    "shaft_misalignment": "F2",
    "overheating": "F3",
    "sensor_drift": "F4",
    "intermittent": "F5",
}

METADATA_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "fault_type",
    "fault_id",
    "severity",
    "seed",
    "split",
    "operating_point",
    "op_index",
    "rpm",
    "load_nm",
    "duration_s",
    "onset_mode",
    "onset_time_s",
    "target_channel",
    "fault_params_json",
    "source",
)

SPLITS: tuple[str, ...] = ("train", "val", "test")

LIMITATIONS: str = (
    "SYNTHETIC-DATA LIMITATIONS (Phase 3 dataset). This dataset is fully "
    "synthetic: a healthy simulator perturbed by mechanism-based fault models "
    "(group-B simplifications per docs/assumptions.md). It does NOT reproduce "
    "the full distribution of real factory failures (no validated absolute "
    "levels, single fault per sample, compressed degradation time, white "
    "Gaussian noise, lumped thermal node). Use it to AUGMENT real labeled "
    "data, never as a replacement; report transfer numbers as in-distribution "
    "unless evaluated on locked real data. Determinism is version-bound "
    "(B.12). Do not use locked test data to tune generation parameters."
)


def canonicalize(fault_type: str) -> str:
    """Map a class alias (e.g. 'F1') to its canonical label."""
    key = str(fault_type).strip()
    if key in CLASSES:
        return key
    if key in ALIASES:
        return ALIASES[key]
    raise ValueError(f"unknown fault class {fault_type!r}; expected one of "
                     f"{list(CLASSES) + list(ALIASES)}")


def validate_metadata(frame) -> list[str]:
    """Return a list of schema violations (empty == valid)."""
    problems: list[str] = []
    for col in METADATA_COLUMNS:
        if col not in frame.columns:
            problems.append(f"missing column {col}")
    if problems:
        return problems
    if frame.empty:
        return ["metadata is empty"]
    if frame["sample_id"].duplicated().any():
        problems.append("duplicate sample_id")
    bad_class = set(frame["fault_type"]) - set(CLASSES)
    if bad_class:
        problems.append(f"unknown fault_type values: {sorted(bad_class)}")
    if ((frame["severity"] < 0.0) | (frame["severity"] > 1.0)).any():
        problems.append("severity outside [0, 1]")
    if (frame["source"] != "synthetic").any():
        problems.append("source must be 'synthetic'")
    if frame["seed"].duplicated().any():
        problems.append("seeds must be unique across samples (leakage guard)")
    return problems
