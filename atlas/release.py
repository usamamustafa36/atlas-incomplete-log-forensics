"""Package the paired complete/lossy ATLAS provenance corpus for open-source release.

This closes Objective 1 of the TH-1: "Release the derived dataset and tooling
open-source so it fills the paired-benchmark gap." For every experimental unit it
bundles

  * the **complete** provenance graph (real ATLAS ground truth),
  * one **lossy** variant per mechanism-grounded loss model (burst / tail / uniform),
    each with the EXACT set of removed edges (the held-out reconstruction target), and
  * the unit's ATT&CK technique labels (rule-detectable techniques on the complete graph),

plus a machine-readable ``manifest.json``, a ``SCHEMA.md`` derived from ``schema.py``,
an MIT ``LICENSE`` and a ``README.md``, then tars the tree into a single reproducible
archive under ``runs/atlas/release/``.

Run:  cd thesis/code && CUDA_VISIBLE_DEVICES="" .venv/bin/python -m atlas.release
"""
from __future__ import annotations

import json
import tarfile
import time
from pathlib import Path

import torch

from atlas import schema
from atlas.loss import LOSS_MODELS, apply_loss
from atlas.mapper import TECHNIQUES, present_set


def _schema_md() -> str:
    lines = ["# ATLAS provenance schema\n",
             f"Node feature width: {schema.FEATURE_DIM} (deterministic blake2b hash buckets).\n",
             "## Node types\n"]
    lines += [f"- `{nt}`" for nt in schema.NODE_TYPES]
    lines.append("\n## Edge (relation) types — (src, relation, dst)\n")
    lines += [f"- (`{s}`, `{r}`, `{d}`)" for (s, r, d) in schema.EDGE_TYPES]
    lines.append("\n## ATT&CK Enterprise techniques covered by the rule mapper\n")
    lines += [f"- `{t}` — {desc}" for t, desc in TECHNIQUES.items()]
    return "\n".join(lines) + "\n"


_LICENSE = (
    "MIT License\n\n"
    "Copyright (c) 2026 Usama Mustafa\n\n"
    "Permission is hereby granted, free of charge, to any person obtaining a copy "
    "of this dataset and associated documentation files (the \"Dataset\"), to deal "
    "in the Dataset without restriction, including without limitation the rights to "
    "use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies "
    "of the Dataset, subject to the following conditions:\n\n"
    "The above copyright notice and this permission notice shall be included in all "
    "copies or substantial portions of the Dataset. Derived from the publicly released "
    "ATLAS dataset (Alsaheel et al., USENIX Security 2021); cite ATLAS accordingly.\n\n"
    "THE DATASET IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND.\n"
)


def _readme(meta: dict) -> str:
    return (
        "# ATLAS paired complete/lossy provenance corpus\n\n"
        f"Generated {meta['generated']}. {meta['n_units']} experimental units "
        f"({meta['n_folds']} leave-one-scenario-out folds), derived from the ATLAS "
        "attack scenarios (S1-S4 single-host, M1-M6 multi-host).\n\n"
        "Each `data/<unit_id>.pt` is a `torch.load(..., weights_only=False)` dict:\n\n"
        "```\n"
        "{\n"
        "  'unit_id', 'scenario_id',\n"
        "  'complete':  HeteroData,          # real ATLAS provenance = ground truth\n"
        "  'techniques': [ATT&CK ids],        # rule-detectable on the complete graph\n"
        "  'variants': {\n"
        "     'uniform'|'burst'|'tail': {\n"
        "        'p', 'achieved',             # target vs realised drop fraction\n"
        "        'lossy':   HeteroData,        # complete minus removed edges\n"
        "        'removed': {edge_type: LongTensor[2,k]},  # held-out reconstruction target\n"
        "     }\n"
        "  }\n"
        "}\n"
        "```\n\n"
        "Loss models are mechanism-grounded (burst = audit-buffer overflow, tail = "
        "termination-tail, uniform = contrast) with the drop rate swept, not measured. "
        "`tail` uses a smaller p because ATLAS attacks sit in the time-suffix. See "
        "`SCHEMA.md` for node/edge types and `manifest.json` for the unit index.\n"
    )


def build_release(runs_dir: Path, out_dir: Path, p: float, tail_p: float, seed: int) -> dict:
    manifest = json.loads((runs_dir / "manifest.json").read_text())
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    units_meta = []
    for u in manifest["units"]:
        d = torch.load(runs_dir / u["pt"], weights_only=False)
        techniques = sorted(present_set(d))
        variants = {}
        for m in LOSS_MODELS:
            pp = tail_p if m == "tail" else p
            r = apply_loss(d, m, p=pp, seed=seed)
            variants[m] = {"p": pp, "achieved": r.achieved_frac,
                           "lossy": r.lossy, "removed": r.removed}
        torch.save({"unit_id": u["unit_id"], "scenario_id": u["scenario_id"],
                    "complete": d, "techniques": techniques, "variants": variants},
                   data_dir / f"{u['unit_id']}.pt")
        units_meta.append({"unit_id": u["unit_id"], "scenario_id": u["scenario_id"],
                           "file": f"data/{u['unit_id']}.pt", "techniques": techniques,
                           "achieved": {m: round(variants[m]["achieved"], 4) for m in LOSS_MODELS}})
        print(f"  [release] {u['unit_id']:8s} techniques={len(techniques)} "
              + " ".join(f"{m}={variants[m]['achieved']:.2f}" for m in LOSS_MODELS), flush=True)

    n_folds = len({m["scenario_id"] for m in units_meta})
    meta = {"name": "ATLAS paired complete/lossy provenance corpus", "version": "1.0",
            "generated": time.strftime("%Y-%m-%d"), "source": "ATLAS (Alsaheel et al., USENIX Sec 2021)",
            "loss_models": list(LOSS_MODELS), "p": p, "tail_p": tail_p, "seed": seed,
            "feature_dim": schema.FEATURE_DIM, "n_units": len(units_meta), "n_folds": n_folds,
            "units": units_meta}
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "SCHEMA.md").write_text(_schema_md())
    (out_dir / "LICENSE").write_text(_LICENSE)
    (out_dir / "README.md").write_text(_readme(meta))
    return meta


def make_tarball(out_dir: Path, tar_path: Path) -> Path:
    with tarfile.open(tar_path, "w:gz") as tar:
        for f in ("manifest.json", "SCHEMA.md", "LICENSE", "README.md"):
            tar.add(out_dir / f, arcname=f"atlas_paired_loss/{f}")
        for pt in sorted((out_dir / "data").glob("*.pt")):
            tar.add(pt, arcname=f"atlas_paired_loss/data/{pt.name}")
    return tar_path


if __name__ == "__main__":
    import click

    @click.command()
    @click.option("--runs-dir", type=click.Path(exists=True, file_okay=False, path_type=Path),
                  default=Path("runs/atlas"))
    @click.option("--out-dir", type=click.Path(path_type=Path), default=Path("runs/atlas/release"))
    @click.option("--p", type=float, default=0.30, help="drop fraction for uniform/burst")
    @click.option("--tail-p", type=float, default=0.15, help="drop fraction for tail (attack sits in suffix)")
    @click.option("--seed", type=int, default=0)
    def main(runs_dir, out_dir, p, tail_p, seed):
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[release] building corpus -> {out_dir}", flush=True)
        meta = build_release(runs_dir, out_dir, p, tail_p, seed)
        tar = make_tarball(out_dir, out_dir / "atlas_paired_loss_v1.tar.gz")
        size_mb = tar.stat().st_size / 1e6
        print(f"[release] wrote {meta['n_units']} units + manifest/SCHEMA/LICENSE/README")
        print(f"[release] tarball: {tar} ({size_mb:.1f} MB)")

    main()
