"""Batch Stage-1 ingestion: every ATLAS scenario -> typed HeteroData (post-pivot).

Discovers the ingestable *testing* preprocessed-log of every ATLAS scenario, runs
the Stage-1 ingester (``atlas.ingest.ingest_scenario``) on each, and writes one
``runs/atlas/<unit_id>.pt`` per graph plus a ``manifest.json`` describing the
corpus (counts + the leave-one-scenario-out fold grouping downstream eval uses).

Experimental units (resolved by inspecting the released layout, 2026-06-21):
  * S1-S4  -> single-host scenarios            -> 1 graph each   (unit_id = "S1" ...)
  * M1-M6  -> multi-host, two hosts h1 + h2     -> 2 graphs each  (unit_id = "M1_h1" ...)
  => 16 graphs total, grouped into 10 *scenario* folds (an M fold holds out BOTH
     of its host graphs). The M-scenarios duplicate each host's log under both
     ``hN/output`` dirs (byte-identical); we take each host's OWN log from its OWN
     dir so sidecars (ips.txt / malicious_labels.txt) resolve and nothing is
     double-counted. The M1-only ``_multi`` merged log is intentionally skipped --
     it exists for one scenario only (not a uniform unit) and its sidecars do not
     resolve under the standard layout.

Usage:
    cd thesis/code
    .venv/bin/python -m atlas.batch_ingest --out-dir runs/atlas
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import click
import torch

from atlas.ingest import _DEFAULT_ATLAS_REPO, ingest_scenario

_SCENARIO_RE = re.compile(r"^[SM]\d+$")
_HOST_RE = re.compile(r"^h\d+$")


@dataclass(frozen=True)
class Unit:
    """One experimental unit = one provenance graph to ingest."""
    unit_id: str        # "S1", "M1_h1", ...
    scenario_id: str    # "S1" ... "M6"  (LOFO fold key)
    host: str | None    # None for S*, "h1"/"h2" for M*
    log_path: Path


def _pick_testing_log(output_dir: Path, host: str | None) -> Path | None:
    """Return the bare testing preprocessed-log in ``output_dir`` (the real log,
    not a derived .dot/.json/seq/story/scenario artifact). For a host, require the
    log to belong to THAT host (its name ends in ``_<host>``) so the duplicated
    cross-host copy is ignored. The ``_multi`` merged log is always skipped."""
    cands = []
    for p in sorted(output_dir.glob("testing_preprocessed_logs_*")):
        if not p.is_file() or "." in p.name:          # derived artifacts carry extensions
            continue
        if p.name.endswith("_multi"):
            continue
        if host is not None and not p.name.endswith(f"_{host}"):
            continue
        cands.append(p)
    return cands[0] if len(cands) == 1 else (cands[0] if cands else None)


def discover_units(paper_experiments: Path) -> list[Unit]:
    """Enumerate the 16 ingestable units across S1-S4 and M1-M6."""
    units: list[Unit] = []
    for scen in sorted(p for p in paper_experiments.iterdir()
                       if p.is_dir() and _SCENARIO_RE.match(p.name)):
        sid = scen.name
        host_dirs = sorted(d for d in scen.iterdir() if d.is_dir() and _HOST_RE.match(d.name))
        if host_dirs:  # multi-host (M*): one unit per host, from that host's own dir
            for hd in host_dirs:
                log = _pick_testing_log(hd / "output", hd.name)
                if log is not None:
                    units.append(Unit(f"{sid}_{hd.name}", sid, hd.name, log))
        else:          # single-host (S*)
            log = _pick_testing_log(scen / "output", None)
            if log is not None:
                units.append(Unit(sid, sid, None, log))
    return units


def _edge_counts_jsonable(edge_counts: dict[tuple[str, str, str], int]) -> dict[str, int]:
    return {"|".join(k): v for k, v in edge_counts.items()}


@click.command()
@click.option("--paper-experiments", type=click.Path(exists=True, file_okay=False, path_type=Path),
              default=lambda: _DEFAULT_ATLAS_REPO / "paper_experiments",
              help="ATLAS paper_experiments/ dir (default: <root>/data/ATLAS/paper_experiments).")
@click.option("--out-dir", type=click.Path(path_type=Path), default=Path("runs/atlas"),
              help="Where to write <unit_id>.pt and manifest.json.")
@click.option("--atlas-repo", type=click.Path(exists=True, file_okay=False, path_type=Path),
              default=lambda: _DEFAULT_ATLAS_REPO, help="ATLAS repo root.")
def main(paper_experiments: Path, out_dir: Path, atlas_repo: Path) -> None:
    units = discover_units(paper_experiments)
    out_dir.mkdir(parents=True, exist_ok=True)
    click.echo(f"[batch] discovered {len(units)} units under {paper_experiments}")

    manifest_units = []
    folds: dict[str, list[str]] = {}
    for u in units:
        click.echo(f"[batch] {u.unit_id:8s} <- {u.log_path.name}")
        res = ingest_scenario(u.log_path, atlas_repo)
        data = res.data
        data.unit_id = u.unit_id
        data.scenario_id = u.scenario_id
        data.host = u.host or ""
        out_pt = out_dir / f"{u.unit_id}.pt"
        torch.save(data, out_pt)
        folds.setdefault(u.scenario_id, []).append(u.unit_id)
        manifest_units.append({
            "unit_id": u.unit_id,
            "scenario_id": u.scenario_id,
            "host": u.host,
            "log": str(u.log_path.relative_to(atlas_repo)),
            "pt": out_pt.name,
            "n_nodes": sum(res.node_counts.values()),
            "n_edges": sum(res.edge_counts.values()),
            "n_relations": len(res.edge_counts),
            "n_malicious": res.n_malicious,
            "node_counts": {k: v for k, v in res.node_counts.items() if v},
            "edge_counts": _edge_counts_jsonable(res.edge_counts),
            "skipped_nodes": res.skipped_nodes,
            "skipped_edges": res.skipped_edges,
        })
        click.echo(f"           nodes={manifest_units[-1]['n_nodes']:>7} "
                   f"edges={manifest_units[-1]['n_edges']:>7} "
                   f"mal={res.n_malicious:>4} "
                   f"rels={manifest_units[-1]['n_relations']:>3}")

    manifest = {
        "generated": date.today().isoformat(),
        "atlas_repo": str(atlas_repo),
        "n_units": len(units),
        "n_scenario_folds": len(folds),
        "scenario_folds": folds,
        "units": manifest_units,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    tot_n = sum(m["n_nodes"] for m in manifest_units)
    tot_e = sum(m["n_edges"] for m in manifest_units)
    tot_m = sum(m["n_malicious"] for m in manifest_units)
    click.echo(f"[batch] DONE: {len(units)} units, {len(folds)} folds -> {out_dir}/manifest.json")
    click.echo(f"[batch] corpus totals: nodes={tot_n} edges={tot_e} malicious={tot_m}")


if __name__ == "__main__":
    main()
