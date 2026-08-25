"""Stage 2 -- mechanism-grounded loss injection on a complete ATLAS graph.

Given a complete provenance ``HeteroData`` (Stage 1 output), remove a set of edges
to manufacture a *lossy* variant, recording EXACTLY which edges were removed. The
removed set is the held-out ground truth the Stage-3 model must predict back.

Three loss models, each grounded in a real telemetry-loss mechanism but with its
rate *swept, not measured* (stated as a limitation):

  * ``uniform`` -- drop edges uniformly at random. Loss uncorrelated with time or
    structure. Not a real failure mode on its own; it is the CONTRAST/stress
    baseline that isolates "does recovery need the loss to be structured?".

  * ``tail`` (termination-tail) -- drop the latest-timestamped edges (a contiguous
    time suffix). Models events lost at process/session termination and at the end
    of a capture window (the audit daemon is torn down before flushing).
    HONEST CAVEAT: because this removes a contiguous suffix with the prefix intact,
    "the tail is most recoverable" is near-definitional; reported as such.

  * ``burst`` (audit-buffer overflow) -- drop temporally-correlated *bursts*
    concentrated in high-rate periods. Models a fixed-size kernel audit ring buffer
    (Linux ``auditd`` past ``audit_backlog_limit``; Windows ETW/Sysmon under load)
    overflowing during activity spikes, so *consecutive* events vanish exactly when
    the system is busiest. Implemented by weighting burst seeds toward high local
    event density and dropping a contiguous run in time order from each seed.

All models target a drop fraction ``p`` of the total edge count and are fully
seeded/reproducible. The drop fraction actually achieved is reported alongside
every downstream metric (never buried).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from torch_geometric.data import HeteroData

EdgeType = tuple[str, str, str]
LOSS_MODELS: tuple[str, ...] = ("uniform", "tail", "burst")


@dataclass
class LossResult:
    """Output of one loss injection."""
    lossy: HeteroData                                   # complete graph minus removed edges
    removed: dict[EdgeType, torch.Tensor]              # triple -> LongTensor [2, k] (src,dst) removed
    removed_time: dict[EdgeType, torch.Tensor]         # triple -> Float64 [k] timestamps of removed
    model: str = ""
    p: float = 0.0
    seed: int = 0
    n_total: int = 0
    n_removed: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def achieved_frac(self) -> float:
        return self.n_removed / self.n_total if self.n_total else 0.0


# ---- flatten the hetero edge set into one global, time-ordered list ----------

def _flatten_edges(data: HeteroData):
    """Return (rels, owner, local, times): parallel arrays over ALL edges.
    rels[i] = triple of edge i, local[i] = its column in that relation's
    edge_index, times[i] = its timestamp."""
    rels: list[EdgeType] = []
    local: list[int] = []
    times: list[float] = []
    for et in data.edge_types:
        ei = data[et].edge_index
        t = data[et].edge_time if "edge_time" in data[et] else torch.zeros(ei.size(1))
        for j in range(ei.size(1)):
            rels.append(et)
            local.append(j)
            times.append(float(t[j]))
    return rels, np.asarray(local), np.asarray(times, dtype=np.float64)


# ---- selection policies: return global indices to remove --------------------

def _select_uniform(times: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(times.size, size=k, replace=False)


def _select_tail(times: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    # latest k edges (ties broken randomly for determinism across equal stamps)
    order = np.lexsort((rng.random(times.size), times))  # ascending by time
    return order[-k:]


def _select_burst(times: np.ndarray, k: int, rng: np.random.Generator,
                  burst_len: int = 25) -> np.ndarray:
    """Contiguous (in time order) bursts seeded toward high local event density."""
    n = times.size
    order = np.argsort(times, kind="stable")          # positions sorted by time
    sorted_t = times[order]
    # local density ~ inverse gap to neighbours (small gap = high rate = overload-prone)
    gaps = np.diff(sorted_t)
    if gaps.size == 0:
        return _select_uniform(times, k, rng)
    inv = 1.0 / (gaps + np.median(gaps) + 1e-9)
    dens = np.empty(n)
    dens[1:] = inv
    dens[0] = inv[0]
    weights = dens / dens.sum()

    chosen = np.zeros(n, dtype=bool)
    guard = 0
    while chosen.sum() < k and guard < 10 * n:
        guard += 1
        seed = rng.choice(n, p=weights)
        end = min(n, seed + burst_len)
        chosen[seed:end] = True
    sel_sorted_positions = np.flatnonzero(chosen)[: k]
    return order[sel_sorted_positions]                # map back to original indices


_SELECTORS = {"uniform": _select_uniform, "tail": _select_tail, "burst": _select_burst}


# ---- build the lossy graph ---------------------------------------------------

def _empty_like_nodes(data: HeteroData) -> HeteroData:
    """Clone all node stores + globals; leave edges to be re-added."""
    out = HeteroData()
    for nt in data.node_types:
        for key, val in data[nt].items():
            out[nt][key] = copy.deepcopy(val) if not torch.is_tensor(val) else val.clone()
    for key in ("unit_id", "scenario_id", "host"):
        if key in data:
            out[key] = data[key]
    return out


def apply_loss(data: HeteroData, model: str, p: float = 0.15, seed: int = 0,
               burst_len: int = 25) -> LossResult:
    """Inject loss model ``model`` at drop fraction ``p`` into ``data``."""
    if model not in _SELECTORS:
        raise ValueError(f"unknown loss model {model!r}; choose from {LOSS_MODELS}")
    rels, local, times = _flatten_edges(data)
    n_total = len(rels)
    k = int(round(p * n_total))
    k = max(0, min(k, n_total))
    rng = np.random.default_rng(seed)

    if model == "burst":
        gidx = _SELECTORS[model](times, k, rng, burst_len=burst_len)
    else:
        gidx = _SELECTORS[model](times, k, rng)
    gidx = np.asarray(gidx, dtype=np.int64)

    # group removed global indices by relation
    removed_local: dict[EdgeType, list[int]] = {}
    for gi in gidx:
        removed_local.setdefault(rels[gi], []).append(int(local[gi]))

    lossy = _empty_like_nodes(data)
    removed: dict[EdgeType, torch.Tensor] = {}
    removed_time: dict[EdgeType, torch.Tensor] = {}
    for et in data.edge_types:
        ei = data[et].edge_index
        t = data[et].edge_time if "edge_time" in data[et] else torch.zeros(ei.size(1), dtype=torch.float64)
        drop = removed_local.get(et, [])
        if drop:
            mask = torch.ones(ei.size(1), dtype=torch.bool)
            mask[torch.tensor(drop, dtype=torch.long)] = False
            removed[et] = ei[:, ~mask].clone()
            removed_time[et] = t[~mask].clone()
            lossy[et].edge_index = ei[:, mask].clone()
            lossy[et].edge_time = t[mask].clone()
        else:
            lossy[et].edge_index = ei.clone()
            lossy[et].edge_time = t.clone()

    n_removed = int(sum(v.size(1) for v in removed.values()))
    return LossResult(
        lossy=lossy, removed=removed, removed_time=removed_time,
        model=model, p=p, seed=seed, n_total=n_total, n_removed=n_removed,
        meta={"burst_len": burst_len if model == "burst" else None},
    )


# ---- CLI: corpus-wide loss statistics (sanity + writeup numbers) -------------

if __name__ == "__main__":
    import json
    from pathlib import Path

    import click

    @click.command()
    @click.option("--runs-dir", type=click.Path(exists=True, file_okay=False, path_type=Path),
                  default=Path("runs/atlas"))
    @click.option("--p", type=float, default=0.15)
    @click.option("--seed", type=int, default=0)
    @click.option("--out", type=click.Path(path_type=Path), default=None)
    def main(runs_dir: Path, p: float, seed: int, out: Path | None):
        manifest = json.loads((runs_dir / "manifest.json").read_text())
        report = []
        for u in manifest["units"]:
            d = torch.load(runs_dir / u["pt"], weights_only=False)
            row = {"unit_id": u["unit_id"]}
            for m in LOSS_MODELS:
                r = apply_loss(d, m, p=p, seed=seed)
                row[m] = {"n_total": r.n_total, "n_removed": r.n_removed,
                          "achieved_frac": round(r.achieved_frac, 4)}
            report.append(row)
            click.echo(f"{u['unit_id']:8s} " + "  ".join(
                f"{m}={row[m]['n_removed']}/{row[m]['n_total']}({row[m]['achieved_frac']:.2f})"
                for m in LOSS_MODELS))
        if out:
            out.write_text(json.dumps({"p": p, "seed": seed, "units": report}, indent=2))
            click.echo(f"[loss] wrote {out}")

    main()
