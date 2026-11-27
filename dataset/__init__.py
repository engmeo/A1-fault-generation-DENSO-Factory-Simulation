"""A1 Phase 3 -- synthetic dataset generation pipeline.

Builds labeled synthetic datasets from the Phase-1 simulator and the Phase-2
mechanism-based fault models (F1-F5) without modifying either. Every sample
carries full provenance (see ``dataset.schema``). All data is synthetic; see
``LIMITATIONS`` in ``dataset.schema`` -- synthetic data augments but never
replaces real labeled data, and no claim of real-world transfer is made.
"""

from .generator import DatasetGenerator, Sample
from .schema import (
    ALIASES,
    CLASSES,
    FAULT_IDS,
    LIMITATIONS,
    METADATA_COLUMNS,
    canonicalize,
    validate_metadata,
)

__all__ = [
    "ALIASES",
    "CLASSES",
    "FAULT_IDS",
    "LIMITATIONS",
    "METADATA_COLUMNS",
    "DatasetGenerator",
    "Sample",
    "canonicalize",
    "validate_metadata",
]
