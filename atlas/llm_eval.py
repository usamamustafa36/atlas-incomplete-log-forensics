"""RQ1/RQ2 experiment: does telemetry loss degrade LLM attack-story reconstruction,
and does GNN provenance completion repair it?

Per unit we run the LLM investigator (atlas.investigate) on three graphs:
  * complete   -- the full provenance graph (ceiling reference);
  * lossy      -- complete minus a loss model's drops (burst/tail/uniform);
  * repaired   -- lossy + the GNN's predicted malicious edges (RQ2 intervention).
The SAME symptom seed is used across the three so they are directly comparable.

The reconstructed story is graded against the ATLAS ground truth (atlas.story) with
matchers faithful to how ATLAS names things: IOC/entity matching is by CONTAINMENT
(the LLM emits full paths, GT emits short labels), and techniques match at BASE
granularity (T1059.003 -> T1059). Metrics: IOC recall, technique recall, entity
recall, and HALLUCINATION rate (LLM entities absent from the real graph).

The GNN repair model is cross-fitted (2 scenario folds) per loss model, so a unit is
never repaired by a model trained on it. LLM backend = Claude via `claude -p`
(subscription). Stochasticity handled by reporting means; the run logs every raw reply.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from atlas.investigate import investigate, pick_seed
from atlas.loss import LOSS_MODELS, apply_loss
from atlas.model import NBFNet, build_sample, train_model
from atlas.eval import reconstruct_malicious
from atlas.story import load_ground_truth


# ---- matchers ----------------------------------------------------------------

def _base_tech(t: str) -> str:
    return re.sub(r"\..*$", "", str(t).strip().upper())


def _contained(gt_item: str, candidates: set[str]) -> bool:
    g = gt_item.strip().lower()
    if not g:
        return False
    return any(g in c or c in g for c in candidates if c)


def score_story(story, gt, graph_entities: set[str]) -> dict:
    cand = {c.lower() for c in (story.iocs | story.entities)}
    ioc_hits = sum(1 for x in gt.iocs if _contained(x, cand))
    ent_hits = sum(1 for x in gt.entities if _contained(x, cand))
    gt_btech = {_base_tech(t) for t in gt.techniques}
    st_btech = {_base_tech(t) for t in story.techniques}
    tech_hits = len(gt_btech & st_btech)
    # hallucination: LLM entities that match NOTHING in the real graph (fabricated)
    hall = sum(1 for e in story.entities if not _contained(e, graph_entities))
    return {
        "ok": story.ok,
        "ioc_recall": ioc_hits / max(len(gt.iocs), 1),
        "entity_recall": ent_hits / max(len(gt.entities), 1),
        "technique_recall": tech_hits / max(len(gt_btech), 1),
        "hallucination_rate": hall / max(len(story.entities), 1),
        "n_llm_entities": len(story.entities),
        "n_llm_techniques": len(st_btech),
    }


def _graph_entities(data) -> set[str]:
    out = set()
    for nt in data.node_types:
        out |= {str(n).lower() for n in data[nt].node_name}
    return out


# ---- cross-fitted repair models ---------------------------------------------

def _train_repair_models(units, runs_dir: Path, loss_model: str, p: float, seed: int,
                         steps: int, batch: int, n_neg: int, k: int, dim: int):
    """Two scenario folds -> a NBFNet per fold trained on the OTHER fold. Returns
    {unit_id: trained_model_for_repairing_that_unit}."""
    scen = sorted({u["scenario_id"] for u in units})
    if len(scen) < 2:
        raise ValueError(
            f"cross-fitted repair needs >=2 scenarios, got {scen}. "
            "For a smoke test use --limit >=4 so it spans two scenarios "
            "(e.g. M1_h1,M1_h2,M2_h1,M2_h2)."
        )
    half = len(scen) // 2
    foldA = set(scen[:half]); foldB = set(scen[half:])
    samples_by_unit = {}
    for u in units:
        d = torch.load(runs_dir / u["pt"], weights_only=False)
        r = apply_loss(d, loss_model, p=p, seed=seed)
        samples_by_unit[u["unit_id"]] = (d, r, build_sample(r.lossy, r.removed), u["scenario_id"])
    models = {}
    for train_folds, test_folds in ((foldB, foldA), (foldA, foldB)):
        tr = [samples_by_unit[u["unit_id"]][2] for u in units if u["scenario_id"] in train_folds]
        net = NBFNet(dim=dim, n_base_rels=tr[0].homo.n_base_rels, n_layers=3)
        train_model(net, tr, steps=steps, batch=batch, n_neg=n_neg, k=k, seed=seed, log_every=0)
        for u in units:
            if u["scenario_id"] in test_folds:
                models[u["unit_id"]] = net
    return models, samples_by_unit


# ---- driver ------------------------------------------------------------------

def run(units, runs_dir: Path, repo: Path, out_dir: Path, *, model: str, p: float,
        loss_models, seed: int, steps: int, batch: int, n_neg: int, k: int, dim: int,
        max_nodes: int, max_edges: int, complete_rows=None, resume_rows=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []

    # rows reusable from prior runs, keyed (unit, loss, condition). --complete-from
    # contributes only ceiling rows (they are p-independent); --resume-from
    # contributes EVERY ok row so only failed/missing cells get fresh LLM calls.
    # Failed (ok=False) rows are never reused -- resuming is what re-runs them.
    reuse = {}
    for src_rows, only_complete in ((complete_rows, True), (resume_rows, False)):
        for r in src_rows or []:
            if not r.get("ok"):
                continue
            if only_complete and r.get("condition") != "complete":
                continue
            reuse[(r["unit"], r.get("loss", "none"), r["condition"])] = r
    if reuse:
        print(f"[llm] reusing {len(reuse)} ok rows from prior run(s); only failed/missing "
              f"(unit, condition) cells get LLM calls", flush=True)

    # ground truth + complete-graph story (once per unit; seed reused everywhere)
    gt_by_unit, seed_by_unit, complete_by_unit, gent_by_unit = {}, {}, {}, {}
    for u in units:
        d = torch.load(runs_dir / u["pt"], weights_only=False)
        complete_by_unit[u["unit_id"]] = d
        gt_by_unit[u["unit_id"]] = load_ground_truth(d, repo / u["log"], u["scenario_id"])
        seed_by_unit[u["unit_id"]] = pick_seed(d)
        gent_by_unit[u["unit_id"]] = _graph_entities(d)

    active = [u for u in units if seed_by_unit[u["unit_id"]] is not None]

    print("[llm] complete-graph stories (ceiling)...", flush=True)
    for u in active:
        uid = u["unit_id"]; sd = seed_by_unit[uid]
        m = reuse.get((uid, "none", "complete"))
        if m is None:
            story, _ = investigate(complete_by_unit[uid], model=model, seed=sd,
                                   max_nodes=max_nodes, max_edges=max_edges)
            m = score_story(story, gt_by_unit[uid], gent_by_unit[uid])
            m.update({"unit": uid, "scenario": u["scenario_id"], "loss": "none", "condition": "complete"})
        rows.append(m)
        print(f"  {uid:8s} complete  IOC={m['ioc_recall']:.2f} tech={m['technique_recall']:.2f} "
              f"hall={m['hallucination_rate']:.2f} ok={m['ok']}", flush=True)
        (out_dir / "rows.json").write_text(json.dumps(rows, indent=2))

    # lossy + repaired per loss model
    for lm in loss_models:
        need_lossy = [u for u in active if (u["unit_id"], lm, "lossy") not in reuse]
        need_rep = [u for u in active if (u["unit_id"], lm, "repaired") not in reuse]
        if need_rep:
            print(f"\n[llm] loss={lm}: training cross-fitted repair models...", flush=True)
            repair_models, sbU = _train_repair_models(units, runs_dir, lm, p, seed,
                                                      steps, batch, n_neg, k, dim)
        else:
            # every repaired row is reused -> no training; lossy graphs only if needed
            print(f"\n[llm] loss={lm}: all repaired rows reused; skipping repair training", flush=True)
            repair_models = {}
            sbU = {u["unit_id"]: (complete_by_unit[u["unit_id"]],
                                  apply_loss(complete_by_unit[u["unit_id"]], lm, p=p, seed=seed),
                                  None, u["scenario_id"])
                   for u in need_lossy}
        for u in active:
            uid = u["unit_id"]; sd = seed_by_unit[uid]
            ml = reuse.get((uid, lm, "lossy"))
            mr = reuse.get((uid, lm, "repaired"))
            if ml is None or mr is None:
                d, lossres, sample, _ = sbU[uid]
            # lossy condition
            if ml is None:
                story_l, _ = investigate(lossres.lossy, model=model, seed=sd,
                                         max_nodes=max_nodes, max_edges=max_edges)
                ml = score_story(story_l, gt_by_unit[uid], gent_by_unit[uid])
                ml.update({"unit": uid, "scenario": u["scenario_id"], "loss": lm, "condition": "lossy",
                           "achieved_frac": lossres.achieved_frac})
            rows.append(ml)
            # repaired condition (lossy + GNN-predicted malicious edges)
            if mr is None:
                recon = reconstruct_malicious(sample, lossres.lossy, lossres.removed,
                                              repair_models[uid], n_neg=n_neg, k=k, rng=rng)
                story_r, _ = investigate(recon, model=model, seed=sd,
                                         max_nodes=max_nodes, max_edges=max_edges)
                mr = score_story(story_r, gt_by_unit[uid], gent_by_unit[uid])
                mr.update({"unit": uid, "scenario": u["scenario_id"], "loss": lm, "condition": "repaired",
                           "achieved_frac": lossres.achieved_frac})
            rows.append(mr)
            print(f"  {uid:8s} {lm:7s} lossy IOC={ml['ioc_recall']:.2f}/tech={ml['technique_recall']:.2f}"
                  f"  ->repaired IOC={mr['ioc_recall']:.2f}/tech={mr['technique_recall']:.2f}", flush=True)
            (out_dir / "rows.json").write_text(json.dumps(rows, indent=2))

    _summarize(rows, out_dir, model, p)
    return rows


def _summarize(rows, out_dir: Path, model: str, p: float):
    def agg(cond, loss, field):
        vals = [r[field] for r in rows if r["condition"] == cond
                and (loss is None or r["loss"] == loss) and r.get("ok", True)]
        return float(np.mean(vals)) if vals else 0.0

    L = ["# RQ1/RQ2 — LLM attack-story reconstruction under loss + GNN repair\n",
         f"_LLM = Claude ({model}) via `claude -p` (subscription). Drop fraction p={p}. "
         f"Metrics graded against ATLAS ground truth with containment + base-technique matching._\n",
         "> **Caveats.** LLM outputs are stochastic (single seed here); IOC/entity matching is "
         "by substring containment; technique recall is at base-technique granularity against a "
         "fixed rule-derived GT; the repair model is a budget-limited cross-fitted NBFNet. "
         "`complete` is the ceiling; loss is injected, not measured.\n",
         "## IOC recall / technique recall / hallucination (means)\n",
         "| condition | loss | IOC recall | technique recall | entity recall | hallucination |",
         "|---|---|---|---|---|---|",
         f"| complete | — | {agg('complete',None,'ioc_recall'):.2f} | {agg('complete',None,'technique_recall'):.2f} | {agg('complete',None,'entity_recall'):.2f} | {agg('complete',None,'hallucination_rate'):.2f} |"]
    for lm in LOSS_MODELS:
        if not any(r["loss"] == lm for r in rows):
            continue
        for cond in ("lossy", "repaired"):
            L.append(f"| {cond} | {lm} | {agg(cond,lm,'ioc_recall'):.2f} | "
                     f"{agg(cond,lm,'technique_recall'):.2f} | {agg(cond,lm,'entity_recall'):.2f} | "
                     f"{agg(cond,lm,'hallucination_rate'):.2f} |")
    L.append("\n## Data validity (means above average ok rows ONLY — check this first)\n")
    L.append("| condition | loss | ok / total |")
    L.append("|---|---|---|")
    cells = sorted({(r["condition"], r["loss"]) for r in rows})
    corrupt = False
    for cond, loss in cells:
        sub = [r for r in rows if r["condition"] == cond and r["loss"] == loss]
        n_ok = sum(1 for r in sub if r.get("ok", True))
        warn = ""
        if len(sub) - n_ok > 2:
            warn = " ⚠️ UNTRUSTWORTHY"; corrupt = True
        L.append(f"| {cond} | {loss} | {n_ok}/{len(sub)}{warn} |")
    if corrupt:
        L.append("\n> ⚠️ **Some cells have >2 failed (ok=False) units — their means are NOT "
                 "trustworthy.** Re-run with `--resume-from <this rows.json>` (only failed "
                 "cells are re-called) and confirm with `atlas.analyze_llm`.")

    L.append("\n## RQ2 repair uplift (repaired − lossy)\n")
    L.append("| loss | ΔIOC recall | Δtechnique recall | Δentity recall |")
    L.append("|---|---|---|---|")
    for lm in LOSS_MODELS:
        if not any(r["loss"] == lm for r in rows):
            continue
        d_ioc = agg("repaired", lm, "ioc_recall") - agg("lossy", lm, "ioc_recall")
        d_tech = agg("repaired", lm, "technique_recall") - agg("lossy", lm, "technique_recall")
        d_ent = agg("repaired", lm, "entity_recall") - agg("lossy", lm, "entity_recall")
        L.append(f"| {lm} | {d_ioc:+.2f} | {d_tech:+.2f} | {d_ent:+.2f} |")
    L.append("\n## Honest reading\n")
    L.append("- **RQ1:** compare `lossy` rows to `complete` — the drop is how much telemetry loss "
             "costs the LLM investigator (the gap the 2025 systems never measured).")
    L.append("- **RQ2:** ΔIOC/Δtechnique > 0 means GNN completion restored attack signal the LLM "
             "then recovered. This is where the GNN earns its place — downstream forensic uplift, "
             "not raw edge-ranking (so the Adamic-Adar comparison is no longer the headline).")
    L.append("- `tail` loss should hurt most and repair most (it removes the rare attack edges).")
    (out_dir / "LLM_RESULTS.md").write_text("\n".join(L) + "\n")
    print(f"[llm] wrote {out_dir/'LLM_RESULTS.md'}", flush=True)


if __name__ == "__main__":
    import click

    @click.command()
    @click.option("--runs-dir", type=click.Path(exists=True, file_okay=False, path_type=Path), default=Path("runs/atlas"))
    @click.option("--out-dir", type=click.Path(path_type=Path), default=Path("runs/atlas/llm"))
    @click.option("--model", default="sonnet")
    @click.option("--p", type=float, default=0.30)
    @click.option("--loss-models", default="burst,tail,uniform")
    @click.option("--steps", type=int, default=120)
    @click.option("--batch", type=int, default=16)
    @click.option("--n-neg", type=int, default=50)
    @click.option("--k", type=int, default=2)
    @click.option("--dim", type=int, default=32)
    @click.option("--max-nodes", type=int, default=60)
    @click.option("--max-edges", type=int, default=120)
    @click.option("--seed", type=int, default=0)
    @click.option("--limit", type=int, default=0, help="only first N units (smoke)")
    @click.option("--complete-from", type=click.Path(path_type=Path), default=None,
                  help="reuse complete-graph (ceiling) rows from this rows.json; "
                       "skips the p-independent ceiling LLM calls")
    @click.option("--resume-from", type=click.Path(path_type=Path), default=None,
                  help="reuse ALL ok rows (any condition) from this rows.json and re-run "
                       "only failed/missing cells. Must come from a run with the same "
                       "--model/--p/--seed. Pass a BACKUP copy if --out-dir is the same "
                       "directory (rows.json is rewritten incrementally).")
    def main(runs_dir, out_dir, model, p, loss_models, steps, batch, n_neg, k, dim,
             max_nodes, max_edges, seed, limit, complete_from, resume_from):
        man = json.loads((runs_dir / "manifest.json").read_text())
        repo = Path(man["atlas_repo"])
        units = man["units"][:limit] if limit else man["units"]
        lms = [x.strip() for x in loss_models.split(",") if x.strip()]
        complete_rows = json.loads(Path(complete_from).read_text()) if complete_from else None
        resume_rows = json.loads(Path(resume_from).read_text()) if resume_from else None
        t0 = time.time()
        run(units, runs_dir, repo, out_dir, model=model, p=p, loss_models=lms, seed=seed,
            steps=steps, batch=batch, n_neg=n_neg, k=k, dim=dim,
            max_nodes=max_nodes, max_edges=max_edges, complete_rows=complete_rows,
            resume_rows=resume_rows)
        print(f"[llm] DONE in {time.time()-t0:.0f}s", flush=True)

    main()
