"""ATLAS scenario -> typed PyG HeteroData provenance graph (post-pivot Stage 1).

Takes one ATLAS preprocessed-log file as the *complete* ground-truth graph. We
reuse ATLAS's own ``construct_G`` to parse the log into a networkx MultiDiGraph --
the FULL graph, *before* ATLAS's attack-subgraph extraction and leaf abstraction,
which are lossy and not wanted here -- then convert it to a heterogeneous PyG graph.

Why reuse ATLAS's parser instead of reimplementing it: ``construct_G`` encodes many
dataset-specific CSV quirks (DNS, web referrals, file-access flags, socket session
pairing). Reimplementing it would be ~500 lines of duplicated, error-prone logic;
importing it is the honest, correct choice and keeps us byte-faithful to the
released data. The loss models in ``loss/`` will later be applied to this complete
graph to manufacture the paired lossy variants.

Usage:
    PY=.venv/bin/python
    $PY -m atlas.ingest \
        --log ../../data/ATLAS/paper_experiments/S1/output/testing_preprocessed_logs_S1-CVE-2015-5122_windows \
        --out runs/atlas/S1_testing.pt
ips.txt and malicious_labels.txt are resolved automatically from the ATLAS
scenario layout (override with --ips / --labels).
"""
from __future__ import annotations

import hashlib
import importlib
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import click
import torch
from torch_geometric.data import HeteroData

from atlas.schema import ATLAS_NODE_TYPE_MAP, FEATURE_DIM, NODE_TYPES

# Default location of the ATLAS repo (override with the ATLAS_REPO env var).
# repo layout: <root>/thesis/code/atlas/ingest.py  ->  parents[3] == <root>
_DEFAULT_ATLAS_REPO = Path(__file__).resolve().parents[3] / "data" / "ATLAS"


# ---- ATLAS parser bridge ----------------------------------------------

def _load_atlas_graph_generator(atlas_repo: Path):
    """Import ATLAS's ``graph_generator`` as a module. Its ``__main__`` guard makes
    import side-effect free apart from defining module-level globals, which we
    overwrite per build below."""
    os.environ.setdefault("MPLBACKEND", "Agg")  # headless: graph_generator imports pyplot
    repo = str(atlas_repo)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    return importlib.import_module("graph_generator")


def build_full_graph(log_path: Path, ips_path: Path, atlas_repo: Path):
    """Parse one ATLAS preprocessed-log file into the FULL networkx provenance
    graph (no subgraph extraction, no leaf abstraction)."""
    gg = _load_atlas_graph_generator(atlas_repo)
    with open(log_path, "r", errors="replace") as fh:
        lines = fh.readlines()
    with open(ips_path, "r", errors="replace") as fh:
        hosts_ips = [ip.lower().rstrip() for ip in fh.readlines() if ip.strip()]
    if not hosts_ips:
        raise ValueError(f"no host IPs found in {ips_path}; construct_G needs hosts_ips[0]")
    # construct_G is global-stateful: reset every global it touches before calling.
    gg.lines = lines
    gg.hosts_ips = hosts_ips
    gg.processes = {}
    gg.G = None
    gg.construct_G()
    return gg.G


# ---- networkx -> HeteroData -------------------------------------------

def _stable_hash(s: str) -> int:
    """Process-independent hash (builtin hash() is salted per process)."""
    return int.from_bytes(hashlib.blake2b(s.encode(errors="replace"), digest_size=8).digest(), "big")


def _node_feat(name: str, ntype: str) -> list[float]:
    feat = [0.0] * FEATURE_DIM
    feat[_stable_hash(f"{ntype}:{name}") % FEATURE_DIM] = 1.0
    feat[0] = min(len(name), 256) / 256.0  # length signal on a reserved slot
    return feat


def _canon_type(raw: str) -> str | None:
    return ATLAS_NODE_TYPE_MAP.get((raw or "").lower())


@dataclass
class IngestResult:
    data: HeteroData
    node_counts: dict[str, int]
    edge_counts: dict[tuple[str, str, str], int]
    n_malicious: int
    skipped_nodes: int
    skipped_edges: int


def to_heterodata(G, malicious_labels: list[str]) -> IngestResult:
    """Convert a parsed ATLAS networkx MultiDiGraph to a typed PyG HeteroData.

    A node is flagged malicious if any ATLAS malicious-label string is a substring
    of its (lower-cased) node name -- mirroring how ATLAS names attack entities
    (e.g. "payload.exe" matches process "c:/users/.../payload.exe_892"). Approximate
    by design; documented as a limitation.
    """
    mal = [m.lower().strip() for m in malicious_labels if m.strip()]

    idx: dict[str, dict[str, int]] = {t: {} for t in NODE_TYPES}
    feats: dict[str, list[list[float]]] = {t: [] for t in NODE_TYPES}
    names: dict[str, list[str]] = {t: [] for t in NODE_TYPES}
    mal_mask: dict[str, list[float]] = {t: [] for t in NODE_TYPES}
    node_canon: dict[str, str] = {}

    skipped_nodes = 0
    for n, ndata in G.nodes(data=True):
        ct = _canon_type(ndata.get("type", ""))
        name = str(n)
        if ct is None:
            skipped_nodes += 1
            continue
        node_canon[name] = ct
        if name not in idx[ct]:
            idx[ct][name] = len(idx[ct])
            feats[ct].append(_node_feat(name, ct))
            names[ct].append(name)
            mal_mask[ct].append(1.0 if any(m in name for m in mal) else 0.0)

    edges: dict[tuple[str, str, str], list[tuple[int, int, float]]] = defaultdict(list)
    skipped_edges = 0
    for u, v, edata in G.edges(data=True):
        su, sv = node_canon.get(str(u)), node_canon.get(str(v))
        rel = edata.get("type")
        if su is None or sv is None or not rel:
            skipped_edges += 1
            continue
        try:
            ts = float(edata.get("timestamp", 0) or 0)
        except (TypeError, ValueError):
            ts = 0.0
        edges[(su, rel, sv)].append((idx[su][str(u)], idx[sv][str(v)], ts))

    data = HeteroData()
    node_counts: dict[str, int] = {}
    for t in NODE_TYPES:
        if feats[t]:
            data[t].x = torch.tensor(feats[t], dtype=torch.float32)
            data[t].y_malicious = torch.tensor(mal_mask[t], dtype=torch.float32)
        else:
            data[t].x = torch.zeros((0, FEATURE_DIM), dtype=torch.float32)
            data[t].y_malicious = torch.zeros((0,), dtype=torch.float32)
        data[t].node_name = names[t]
        node_counts[t] = len(names[t])

    edge_counts: dict[tuple[str, str, str], int] = {}
    for (s, r, d), triples in edges.items():
        ei = torch.tensor([[a for a, _, _ in triples],
                           [b for _, b, _ in triples]], dtype=torch.long)
        et = torch.tensor([c for _, _, c in triples], dtype=torch.float64)
        data[s, r, d].edge_index = ei
        data[s, r, d].edge_time = et
        edge_counts[(s, r, d)] = ei.size(1)

    n_mal = int(sum(int(v) for t in NODE_TYPES for v in mal_mask[t]))
    return IngestResult(data, node_counts, edge_counts, n_mal, skipped_nodes, skipped_edges)


# ---- scenario layout helpers ------------------------------------------

def resolve_sidecars(log_path: Path) -> tuple[Path | None, Path | None]:
    """From a preprocessed-log path (<scenario>/output/<log>), locate its
    ips.txt and malicious_labels.txt under the matching {testing,training}_logs/."""
    name = log_path.name
    scenario_root = log_path.parent.parent
    for split, prefix in (("testing_logs", "testing_preprocessed_logs_"),
                          ("training_logs", "training_preprocessed_logs_")):
        if name.startswith(prefix):
            base = scenario_root / split / name[len(prefix):]
            return base / "ips.txt", base / "malicious_labels.txt"
    return None, None


def ingest_scenario(log_path: Path, atlas_repo: Path,
                    ips_path: Path | None = None,
                    labels_path: Path | None = None) -> IngestResult:
    """Library entry point: ATLAS preprocessed log -> IngestResult (HeteroData)."""
    res_ips, res_labels = resolve_sidecars(log_path)
    ips_path = ips_path or res_ips
    labels_path = labels_path or res_labels
    if ips_path is None or not Path(ips_path).exists():
        raise FileNotFoundError(f"could not resolve ips.txt for {log_path}; pass ips_path")
    labels: list[str] = []
    if labels_path and Path(labels_path).exists():
        labels = Path(labels_path).read_text(errors="replace").splitlines()
    G = build_full_graph(log_path, Path(ips_path), atlas_repo)
    return to_heterodata(G, labels)


# ---- CLI ---------------------------------------------------------------

@click.command()
@click.option("--log", "log", required=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="ATLAS preprocessed-log file (output/<testing|training>_preprocessed_logs_*).")
@click.option("--out", type=click.Path(path_type=Path), default=None,
              help="Where to save the HeteroData (.pt). Omit to just print a summary.")
@click.option("--ips", "ips", type=click.Path(exists=True, path_type=Path), default=None,
              help="Override ips.txt (else resolved from scenario layout).")
@click.option("--labels", "labels", type=click.Path(exists=True, path_type=Path), default=None,
              help="Override malicious_labels.txt (else resolved from scenario layout).")
@click.option("--atlas-repo", type=click.Path(exists=True, file_okay=False, path_type=Path),
              default=lambda: Path(os.environ.get("ATLAS_REPO", str(_DEFAULT_ATLAS_REPO))),
              help="Path to the ATLAS repo (default: <root>/data/ATLAS or $ATLAS_REPO).")
def main(log: Path, out: Path | None, ips: Path | None,
         labels: Path | None, atlas_repo: Path) -> None:
    click.echo(f"[ingest] parsing {log.name} via ATLAS construct_G (full graph) ...")
    res = ingest_scenario(log, atlas_repo, ips_path=ips, labels_path=labels)
    nz = {k: v for k, v in res.node_counts.items() if v}
    click.echo(f"[ingest] nodes by type: {nz}  (total {sum(nz.values())})")
    click.echo(f"[ingest] relations: {len(res.edge_counts)}  total edges: {sum(res.edge_counts.values())}")
    for (s, r, d), c in sorted(res.edge_counts.items(), key=lambda x: -x[1]):
        click.echo(f"           ({s} -{r}-> {d}): {c}")
    click.echo(f"[ingest] malicious nodes matched: {res.n_malicious}")
    if res.skipped_nodes or res.skipped_edges:
        click.echo(f"[ingest] skipped (untyped) nodes={res.skipped_nodes} edges={res.skipped_edges}")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(res.data, out)
        click.echo(f"[ingest] saved -> {out}")


if __name__ == "__main__":
    main()
