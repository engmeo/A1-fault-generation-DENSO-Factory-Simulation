"""Phase 3 CLI: generate the MVP synthetic dataset from config."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from dataset import DatasetGenerator, LIMITATIONS
from dataset.schema import validate_metadata

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate A1 Phase-3 dataset")
    ap.add_argument("--sim-config", default=str(ROOT / "configs" / "mvp.yaml"))
    ap.add_argument("--config", default=str(ROOT / "configs" / "dataset.yaml"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    sim = yaml.safe_load(open(args.sim_config, encoding="utf-8"))
    ds = yaml.safe_load(open(args.config, encoding="utf-8"))
    gen = DatasetGenerator(sim, ds)
    samples = gen.generate()
    out = args.out or str(ROOT / ds.get("output", {}).get("dir", "data/dataset"))
    paths = gen.save(samples, out)
    meta = gen.metadata_frame(samples)
    problems = validate_metadata(meta)
    print(f"classes: {sorted(meta['fault_type'].unique())}")
    print("counts: " + str(dict(meta['fault_type'].value_counts())))
    print("splits: " + str(dict(meta['split'].value_counts())))
    print(f"severity range: [{meta['severity'].min():.3f}, {meta['severity'].max():.3f}]")
    print(f"seeds unique: {meta['seed'].is_unique} (n={len(meta)})")
    print(f"schema valid: {not problems} {problems if problems else ''}")
    for k, v in paths.items():
        print(f"{k}: {v}")
    print("SYNTHETIC DATA ONLY -- " + LIMITATIONS[:160] + "...")
    return 1 if problems else 0

if __name__ == "__main__":
    raise SystemExit(main())
