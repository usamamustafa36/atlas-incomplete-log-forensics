"""Stage 5 -- leave-one-scenario-out evaluation of forensic edge completion.

For each loss model and each of the 10 scenario folds: train a fresh NBFNet and a
fresh learned baseline on the OTHER scenarios' lossy graphs (predicting the edges
that loss removed), then evaluate NBFNet / baseline / Adamic-Adar on the held-out
scenario. Reports, per loss model:

  * edge completion -- Hits@1/3/10 and MRR over k-hop plausible negatives;
  * uplift -- NBFNet vs the LEARNED baseline (paired per-unit), with Cohen's d,
    Vargha-Delaney A12 and a bootstrap 95% CI (the heuristic floor is reported for
    context only, never as the comparator);
  * ATT&CK Enterprise uplift -- technique recall on the malicious attack subgraph,
    lossy vs reconstructed (lossy + NBFNet's top-1 predicted malicious edges), with
    temperature-calibrated confidence (ECE before/after);
  * RQ1 ceiling -- the same NBFNet at a low uniform drop, as an easy reference point.

Every number is reported with its achieved drop fraction. CPU-only; budgets are
deliberately small so the whole sweep finishes on one machine (stated limitation).

Run:  cd thesis/code && CUDA_VISIBLE_DEVICES="" .venv/bin/python -m atlas.eval
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from atlas.loss import apply_loss
from atlas.mapper import (TECHNIQUES, attack_uplift, calibrate_temperature, confidence,
                          detect_techniques, ece, present_set)
from atlas.model import (HeteroLinkBaseline, NBFNet, TimeHeteroNBFNet, adamic_adar_scores,
                         build_sample, rank_eval, sample_candidates, train_model)
from atlas.schema import FEATURE_DIM


# ---- effect sizes ------------------------------------------------------------

def cohen_d_paired(a: list[float], b: list[float]) -> float:
    d = np.asarray(a) - np.asarray(b)
    return float(d.mean() / (d.std(ddof=1) + 1e-12)) if len(d) > 1 else 0.0


def vargha_a12(a: list[float], b: list[float]) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if a.size == 0 or b.size == 0:
        return 0.5
    gt = sum((x > b).sum() for x in a)
    eq = sum((x == b).sum() for x in a)
    return float((gt + 0.5 * eq) / (a.size * b.size))


def bootstrap_ci(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    if d.size == 0:
        return [0.0, 0.0]
    means = [d[rng.integers(0, d.size, d.size)].mean() for _ in range(n_boot)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


# ---- completion accuracy: P/R/F1 from pooled positive vs best-negative scores -----

def prf_at(pos, neg, tau: float) -> dict:
    """Treat each held-out positive edge as a target and its top competing negative as a
    distractor; predict 'edge present' when score > tau."""
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    tp = int((pos > tau).sum()); fn = int((pos <= tau).sum()); fp = int((neg > tau).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "threshold": float(tau)}


def best_f1_threshold(pos, neg) -> float:
    """Threshold that maximises F1 on the given scores (used on the RQ1 ceiling)."""
    both = np.concatenate([np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)])
    if both.size == 0:
        return 0.0
    grid = np.quantile(both, np.linspace(0.02, 0.98, 49))
    best_t, best_f = float(grid[0]), -1.0
    for t in grid:
        f = prf_at(pos, neg, float(t))["f1"]
        if f > best_f:
            best_f, best_t = f, float(t)
    return best_t


# ---- reconstruction for ATT&CK ----------------------------------------------

def _mal_global(lossy) -> np.ndarray:
    return torch.cat([lossy[nt].y_malicious for nt in lossy.node_types]).gt(0.5).numpy()


def reconstruct_malicious(sample, lossy, removed, scorer, *, n_neg: int, k: int,
                          rng: np.random.Generator, max_edges: int = 400):
    """recon = lossy + scorer's top-1 prediction for each REMOVED edge incident to a
    malicious node (the attack subgraph). Ties ATT&CK uplift directly to Hits@1 on
    the attack edges."""
    homo = sample.homo
    malg = _mal_global(lossy)
    id_to_rel = {v: kk for kk, v in homo.rel_to_id.items()}
    mal_pos = [(h, r, t) for (h, r, t) in sample.positives if malg[h] or malg[t]]
    if not mal_pos:
        return copy.deepcopy(lossy)
    if len(mal_pos) > max_edges:
        mal_pos = [mal_pos[i] for i in rng.choice(len(mal_pos), size=max_edges, replace=False)]

    recon = copy.deepcopy(lossy)
    add: dict[tuple, list[tuple[int, int]]] = {}
    for i in range(0, len(mal_pos), 64):
        chunk = mal_pos[i:i + 64]
        heads, qrels, cand = sample_candidates(sample, chunk, n_neg, k, rng)
        if isinstance(scorer, torch.nn.Module):
            scorer.eval()
            with torch.no_grad():
                sc = scorer(homo, heads, qrels, cand)
        else:
            sc = scorer(homo, heads, cand)
        # random tie-break: argmax returns the FIRST maximal index, and col 0 of cand
        # is the true tail, so an all-tied scorer would get a free perfect pick.
        perm = torch.from_numpy(
            rng.permuted(np.tile(np.arange(cand.size(1)), (cand.size(0), 1)), axis=1))
        pick = torch.gather(perm, 1, torch.gather(sc, 1, perm).argmax(dim=1, keepdim=True)).squeeze(1)
        for b, (h, r, t) in enumerate(chunk):
            pred_global = int(cand[b, int(pick[b])])
            triple = id_to_rel[r]
            s, _, dd = triple
            hl = h - homo.offset[s]
            pl = pred_global - homo.offset[dd]
            add.setdefault(triple, []).append((hl, pl))
    for triple, pairs in add.items():
        store = recon[triple]
        ei = store.edge_index
        extra = torch.tensor(pairs, dtype=torch.long).t()
        store.edge_index = torch.cat([ei, extra], dim=1)
        # Keep per-edge attributes length-consistent with edge_index. The dropped
        # edges' true timestamps are unknown (they were lost), so imputed edges are
        # stamped with the latest observed time of their relation -- a placeholder
        # that keeps them last in any time-ordering rather than distorting the early
        # timeline. (Without this, downstream per-edge time indexing goes OOB.)
        if "edge_time" in store:
            t = store.edge_time
            fill = float(t.max()) if t.numel() else 0.0
            store.edge_time = torch.cat([t, torch.full((extra.size(1),), fill, dtype=t.dtype)])
    return recon


# ---- one (loss_model, p) condition over all folds ---------------------------

def run_condition(units, runs_dir: Path, loss_model: str, p: float, label: str, *,
                  steps: int, batch: int, n_neg: int, k: int, dim: int,
                  nbf_layers: int, base_layers: int, max_eval_q: int, seed: int,
                  ablate_nbf: bool = False):
    print(f"\n=== condition {label}: loss={loss_model} p={p} ===", flush=True)
    scen_of = {u["unit_id"]: u["scenario_id"] for u in units}
    folds = sorted({u["scenario_id"] for u in units})

    # cache one loss-injected sample per unit (same across folds; loss seed fixed)
    cache: dict[str, dict] = {}
    for u in units:
        d = torch.load(runs_dir / u["pt"], weights_only=False)
        r = apply_loss(d, loss_model, p=p, seed=seed)
        cache[u["unit_id"]] = {"complete": d, "lossy": r.lossy, "removed": r.removed,
                               "sample": build_sample(r.lossy, r.removed),
                               "achieved": r.achieved_frac}

    per_unit: dict[str, dict] = {}
    calib_rows: list[tuple[int, int]] = []   # (count, present_in_complete) from TRAIN units
    tnbf_pos, tnbf_neg = [], []              # pooled headline scores for P/R/F1
    for fold in folds:
        train_ids = [uid for uid in cache if scen_of[uid] != fold]
        test_ids = [uid for uid in cache if scen_of[uid] == fold]
        train_samples = [cache[uid]["sample"] for uid in train_ids]
        t0 = time.time()
        print(f"  [fold {fold}] train={len(train_ids)} test={len(test_ids)}", flush=True)

        nbr = train_samples[0].homo.n_base_rels
        tnbf = TimeHeteroNBFNet(FEATURE_DIM, dim, nbr, n_layers=nbf_layers)   # headline model
        train_model(tnbf, train_samples, steps=steps, batch=batch, n_neg=n_neg, k=k,
                    seed=seed, log_every=0)
        base = HeteroLinkBaseline(FEATURE_DIM, dim, nbr, base_layers)
        train_model(base, train_samples, steps=steps, batch=batch, n_neg=n_neg, k=k,
                    seed=seed, log_every=0)
        nbf = None   # plain featureless NBFNet -- ablation comparator only
        if ablate_nbf:
            nbf = NBFNet(dim=dim, n_base_rels=nbr, n_layers=nbf_layers)
            train_model(nbf, train_samples, steps=steps, batch=batch, n_neg=n_neg, k=k,
                        seed=seed, log_every=0)

        # calibration rows from the training units (count, present-in-complete)
        for uid in train_ids:
            cnt = detect_techniques(cache[uid]["lossy"])
            truth = present_set(cache[uid]["complete"])
            for tech, c in cnt.items():
                calib_rows.append((c, 1 if tech in truth else 0))

        rng = np.random.default_rng(seed + 1)
        for uid in test_ids:
            s = cache[uid]["sample"]
            mres = {}
            scorers = [("tnbf", tnbf), ("base", base), ("aa", adamic_adar_scores)]
            if nbf is not None:
                scorers.append(("nbf", nbf))
            for name, scorer in scorers:
                r = rank_eval(scorer, s, n_neg=n_neg, k=k, max_queries=max_eval_q, seed=seed + 7)
                if name == "tnbf" and r:
                    tnbf_pos.append(r["pos_scores"]); tnbf_neg.append(r["neg_scores"])
                mres[name] = {kk: vv for kk, vv in r.items()
                              if kk not in ("pos_scores", "neg_scores")} if r else None
            # ATT&CK uplift: recon with the headline model's top-1 on malicious edges
            recon = reconstruct_malicious(s, cache[uid]["lossy"], cache[uid]["removed"],
                                          tnbf, n_neg=n_neg, k=k, rng=rng)
            au = attack_uplift(cache[uid]["complete"], cache[uid]["lossy"], recon)
            per_unit[uid] = {
                "scenario": scen_of[uid], "achieved_frac": cache[uid]["achieved"],
                "tnbf": mres["tnbf"], "base": mres["base"], "aa": mres["aa"],
                "nbf": mres.get("nbf"),
                "attack": {"n_truth": au.n_truth, "recall_lossy": au.recall_lossy,
                           "recall_recon": au.recall_recon, "precision_recon": au.precision_recon},
            }
        print(f"  [fold {fold}] done in {time.time() - t0:.0f}s", flush=True)

    agg = _aggregate(per_unit, calib_rows, cache, loss_model, p, label, seed)
    agg["scores"] = {"pos": torch.cat(tnbf_pos).tolist() if tnbf_pos else [],
                     "neg": torch.cat(tnbf_neg).tolist() if tnbf_neg else []}
    return agg


def _aggregate(per_unit, calib_rows, cache, loss_model, p, label, seed):
    uids = [u for u in per_unit if per_unit[u]["tnbf"]]
    tnbf_mrr = [per_unit[u]["tnbf"]["mrr"] for u in uids]
    base_mrr = [per_unit[u]["base"]["mrr"] for u in uids]
    has_nbf = any(per_unit[u].get("nbf") for u in uids)

    def _mean(field, model):
        vals = [per_unit[u][model][field] for u in uids if per_unit[u].get(model)]
        return float(np.mean(vals)) if vals else 0.0

    # calibration: fit T on train rows, measure ECE before(T=1)/after on same rows
    T = calibrate_temperature(calib_rows)
    probs_pre = [confidence(c, 1.0) for c, _ in calib_rows]
    probs_post = [confidence(c, T) for c, _ in calib_rows]
    labels = [y for _, y in calib_rows]

    attack_lossy = [per_unit[u]["attack"]["recall_lossy"] for u in per_unit]
    attack_recon = [per_unit[u]["attack"]["recall_recon"] for u in per_unit]
    attack_prec = [per_unit[u]["attack"]["precision_recon"] for u in per_unit]

    agg = {
        "label": label, "loss_model": loss_model, "p": p,
        "n_units": len(uids),
        "achieved_frac_mean": float(np.mean([per_unit[u]["achieved_frac"] for u in per_unit])),
        "edge_completion": {
            "tnbf": {f: _mean(f, "tnbf") for f in ("mrr", "hits@1", "hits@3", "hits@10")},
            "base": {f: _mean(f, "base") for f in ("mrr", "hits@1", "hits@3", "hits@10")},
            "aa": {f: _mean(f, "aa") for f in ("mrr", "hits@1", "hits@3", "hits@10")},
            **({"nbf": {f: _mean(f, "nbf") for f in ("mrr", "hits@1", "hits@3", "hits@10")}}
               if has_nbf else {}),
        },
        "uplift_tnbf_vs_base": {
            "delta_mrr": float(np.mean(tnbf_mrr) - np.mean(base_mrr)) if tnbf_mrr else 0.0,
            "cohen_d_paired": cohen_d_paired(tnbf_mrr, base_mrr),
            "vargha_a12": vargha_a12(tnbf_mrr, base_mrr),
            "boot_ci95": bootstrap_ci(tnbf_mrr, base_mrr, seed=seed),
        },
        "attack": {
            "recall_lossy_mean": float(np.mean(attack_lossy)) if attack_lossy else 0.0,
            "recall_recon_mean": float(np.mean(attack_recon)) if attack_recon else 0.0,
            "uplift": float(np.mean(attack_recon) - np.mean(attack_lossy)) if attack_lossy else 0.0,
            "precision_recon_mean": float(np.mean(attack_prec)) if attack_prec else 0.0,
        },
        "calibration": {"temperature": T,
                        "ece_pre": ece(probs_pre, labels), "ece_post": ece(probs_post, labels)},
        "per_unit": per_unit,
    }
    return agg


# ---- write RESULTS.md --------------------------------------------------------

def write_results_md(conditions: list[dict], out: Path, meta: dict):
    L = []
    L.append("# ATLAS forensic-reconstruction results\n")
    L.append(f"_Generated {time.strftime('%Y-%m-%d')} on the ATLAS corpus "
             f"({meta['n_units']} units / {meta['n_folds']} scenario folds, "
             f"leave-one-scenario-out). Budget: {meta['budget']}._\n")
    L.append("> **Scope/caveats.** Loss is injected and its rate swept, not measured "
             "from real lossy captures; uniform-random is the contrast model. The "
             "headline model **T-NBF** is a time-aware heterogeneous-attention NBFNet "
             "(conditional path aggregation + a SeHGNN-style semantic-attention encoder "
             "over node features + a Time2Vec edge-time encoding); the baseline is a "
             "learned relational GCN, `plain-NBF` (when shown) is the featureless "
             "NBFNet ablation, and Adamic-Adar is a non-learned heuristic floor (context "
             "only). Negatives are k-hop plausible nodes of the correct type. ATT&CK "
             "technique recall is over the malicious attack subgraph using a fixed "
             "transparent rule mapper (a proxy, not analyst-labelled); reconstruction "
             "adds T-NBF's top-1 predicted malicious edges. The `tail` model removes a "
             "contiguous time suffix, so its recoverability is partly definitional.\n")

    has_nbf = all("nbf" in c["edge_completion"] for c in conditions)
    L.append("## Edge completion (MRR / Hits@1 / Hits@10)\n")
    hdr = "| loss | drop | T-NBF MRR | Baseline MRR | AdamicAdar MRR |"
    sep = "|---|---|---|---|---|"
    if has_nbf:
        hdr += " plain-NBF MRR |"; sep += "---|"
    hdr += " T-NBF H@1 | T-NBF H@10 |"; sep += "---|---|"
    L.append(hdr); L.append(sep)
    for c in conditions:
        ec = c["edge_completion"]
        row = (f"| {c['label']} | {c['achieved_frac_mean']:.2f} | "
               f"{ec['tnbf']['mrr']:.3f} | {ec['base']['mrr']:.3f} | {ec['aa']['mrr']:.3f} |")
        if has_nbf:
            row += f" {ec['nbf']['mrr']:.3f} |"
        row += f" {ec['tnbf']['hits@1']:.3f} | {ec['tnbf']['hits@10']:.3f} |"
        L.append(row)

    L.append("\n## Uplift: T-NBF vs learned baseline (paired per unit)\n")
    L.append("| loss | ΔMRR | Cohen's d | Vargha Â12 | bootstrap 95% CI |")
    L.append("|---|---|---|---|---|")
    for c in conditions:
        u = c["uplift_tnbf_vs_base"]
        L.append(f"| {c['label']} | {u['delta_mrr']:+.3f} | {u['cohen_d_paired']:.2f} | "
                 f"{u['vargha_a12']:.2f} | [{u['boot_ci95'][0]:+.3f}, {u['boot_ci95'][1]:+.3f}] |")

    L.append("\n## ATT&CK Enterprise technique recall (malicious subgraph)\n")
    L.append("| loss | recall lossy | recall reconstructed | uplift | precision recon | ECE pre→post (T) |")
    L.append("|---|---|---|---|---|---|")
    for c in conditions:
        a = c["attack"]; cal = c["calibration"]
        L.append(f"| {c['label']} | {a['recall_lossy_mean']:.2f} | {a['recall_recon_mean']:.2f} | "
                 f"{a['uplift']:+.2f} | {a['precision_recon_mean']:.2f} | "
                 f"{cal['ece_pre']:.3f}→{cal['ece_post']:.3f} (T={cal['temperature']:.2f}) |")

    # completion accuracy: P/R/F1 at a single threshold derived from the RQ1 ceiling
    ceil = next((c for c in conditions if "ceiling" in c["label"]), conditions[0])
    cs = ceil.get("scores") or {}
    if cs.get("pos") and cs.get("neg"):
        tau = best_f1_threshold(cs["pos"], cs["neg"])
        L.append("\n## Completion accuracy — P/R/F1 @ ceiling-derived threshold\n")
        L.append(f"_Threshold τ={tau:.3f} maximises F1 on the RQ1 ceiling (`{ceil['label']}`), then "
                 "applied unchanged to every condition (not re-tuned per condition). Scored on the "
                 "headline T-NBF: each held-out positive vs its strongest k-hop negative._\n")
        L.append("| loss | precision | recall | F1 |")
        L.append("|---|---|---|---|")
        for c in conditions:
            sc = c.get("scores") or {}
            if sc.get("pos"):
                prf = prf_at(sc["pos"], sc["neg"], tau)
                L.append(f"| {c['label']} | {prf['precision']:.3f} | {prf['recall']:.3f} | {prf['f1']:.3f} |")

    L.append("\n## Honest reading\n")
    L.append("- **Uplift is over a learned model**, not a feature-blind heuristic, so a "
             "positive ΔMRR means the time-aware hetero-attention T-NBF beats a real GNN "
             "encoder, not a strawman. Keep the **Adamic-Adar** column in view: it is the "
             "non-learned floor, and the learned model earns its complexity only where it "
             "actually exceeds AA (features + edge-time are exactly what AA cannot use).")
    L.append("- **`tail` ≥ `burst` ≥ `uniform` recoverability** is expected: tail removes a "
             "contiguous suffix (near-definitionally recoverable), uniform destroys "
             "structure most. Report the drop fraction alongside every row.")
    L.append("- **ATT&CK uplift** measures recovery of *rule-detectable* attack techniques, "
             "not agreement with a human analyst. It is bounded by Hits@1 on malicious edges.")
    out.write_text("\n".join(L) + "\n")


# ---- severity sweep (RQ2 degradation curves over p, multiple seeds) ----------

def run_sweep(units, runs_dir, p_grid, seeds, tail_cap, **kw):
    rows = []
    for lm in ("uniform", "burst", "tail"):
        for p in p_grid:
            pp = min(p, tail_cap) if lm == "tail" else p
            for sd in seeds:
                label = f"{lm}_p{int(round(pp * 100)):02d}_s{sd}"
                rows.append(run_condition(units, runs_dir, lm, pp, label, seed=sd, **kw))
    return rows


def write_curves_md(rows, out: Path, meta: dict):
    from collections import defaultdict
    grp = defaultdict(list)
    for a in rows:
        grp[(a["loss_model"], round(a["p"], 3))].append(a)
    L = ["# RQ2 severity curves — reconstruction vs telemetry loss (seed-averaged)\n"]
    L.append(f"_Generated {time.strftime('%Y-%m-%d')}; {meta['n_units']} units / "
             f"{meta['n_folds']} folds; seeds={meta['seeds']}; budget: {meta['budget']}._\n")
    L.append("> `tail` is capped at p=0.15: on ATLAS the attack sits in the time-suffix, so a "
             "larger tail cut deletes almost all malicious edges (degenerate). Achieved drop "
             "fraction is shown in parentheses.\n")
    L.append("| loss | p (drop) | T-NBF MRR (mean±std) | AdamicAdar MRR | ATT&CK recall uplift | seeds |")
    L.append("|---|---|---|---|---|---|")
    for lm in ("uniform", "burst", "tail"):
        for (_, p) in sorted([g for g in grp if g[0] == lm], key=lambda g: g[1]):
            aggs = grp[(lm, p)]
            mrr = [a["edge_completion"]["tnbf"]["mrr"] for a in aggs]
            aa = [a["edge_completion"]["aa"]["mrr"] for a in aggs]
            upl = [a["attack"]["uplift"] for a in aggs]
            frac = float(np.mean([a["achieved_frac_mean"] for a in aggs]))
            L.append(f"| {lm} | {p:.2f} ({frac:.2f}) | {np.mean(mrr):.3f}±{np.std(mrr):.3f} | "
                     f"{np.mean(aa):.3f} | {np.mean(upl):+.3f} | {len(aggs)} |")
    out.write_text("\n".join(L) + "\n")


# ---- CLI --------------------------------------------------------------------

if __name__ == "__main__":
    import click

    @click.command()
    @click.option("--runs-dir", type=click.Path(exists=True, file_okay=False, path_type=Path),
                  default=Path("runs/atlas"))
    @click.option("--out-dir", type=click.Path(path_type=Path), default=Path("runs/atlas/results"))
    @click.option("--p", type=float, default=0.30, help="main drop fraction")
    @click.option("--steps", type=int, default=120)
    @click.option("--batch", type=int, default=16)
    @click.option("--n-neg", type=int, default=50)
    @click.option("--k", type=int, default=2)
    @click.option("--dim", type=int, default=32)
    @click.option("--nbf-layers", type=int, default=3)
    @click.option("--base-layers", type=int, default=2)
    @click.option("--max-eval-q", type=int, default=250)
    @click.option("--seed", type=int, default=0)
    @click.option("--p-grid", type=str, default="",
                  help="comma p-list for the RQ2 severity sweep, e.g. 0.10,0.20,0.30,0.40")
    @click.option("--seeds", type=str, default="0", help="comma seed-list for the sweep (mean±std)")
    @click.option("--ablate-nbf", is_flag=True, help="also train the plain featureless NBFNet (ablation column)")
    @click.option("--quick", is_flag=True, help="tiny budget smoke run (2 folds, few steps)")
    def main(runs_dir, out_dir, p, steps, batch, n_neg, k, dim, nbf_layers, base_layers,
             max_eval_q, seed, p_grid, seeds, ablate_nbf, quick):
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = json.loads((runs_dir / "manifest.json").read_text())
        units = manifest["units"]
        if quick:
            keep = {"S1", "S2", "M1_h1", "M1_h2"}   # 2 scenario folds
            units = [u for u in units if u["unit_id"] in keep]
            steps, max_eval_q = 8, 40

        tail_p = min(p, 0.15)   # tail>0.15 is degenerate on ATLAS (attack sits in the time-suffix)
        conditions_spec = [("burst", p, "burst"), ("tail", tail_p, "tail"),
                           ("uniform", p, "uniform"), ("uniform", 0.10, "ceiling_uniform10")]
        if quick:
            conditions_spec = [("burst", p, "burst"), ("uniform", 0.10, "ceiling_uniform10")]

        budget = (f"steps={steps} batch={batch} neg={n_neg} k={k} dim={dim} "
                  f"L_nbf={nbf_layers} L_base={base_layers} eval_q={max_eval_q}")

        # RQ2 severity sweep: p-grid x {uniform,burst,tail} x seeds -> CURVES.md
        if p_grid.strip():
            grid = [float(x) for x in p_grid.split(",") if x.strip()]
            seed_list = [int(x) for x in seeds.split(",") if x.strip()]
            rows = run_sweep(units, runs_dir, grid, seed_list, tail_cap=0.15,
                             steps=steps, batch=batch, n_neg=n_neg, k=k, dim=dim,
                             nbf_layers=nbf_layers, base_layers=base_layers,
                             max_eval_q=max_eval_q, ablate_nbf=ablate_nbf)
            for a in rows:
                (out_dir / f"{a['label']}.json").write_text(json.dumps(a, indent=2))
            n_folds = len({u["scenario_id"] for u in units})
            write_curves_md(rows, out_dir / "CURVES.md",
                            {"n_units": len(units), "n_folds": n_folds,
                             "seeds": seed_list, "budget": budget})
            print(f"[eval] wrote {out_dir / 'CURVES.md'}", flush=True)
            return

        results = []
        for lm, pp, label in conditions_spec:
            agg = run_condition(units, runs_dir, lm, pp, label, steps=steps, batch=batch,
                                n_neg=n_neg, k=k, dim=dim, nbf_layers=nbf_layers,
                                base_layers=base_layers, max_eval_q=max_eval_q, seed=seed,
                                ablate_nbf=ablate_nbf)
            results.append(agg)
            (out_dir / f"{label}.json").write_text(json.dumps(agg, indent=2))
            print(f"[eval] wrote {out_dir / f'{label}.json'}", flush=True)

        n_folds = len({u["scenario_id"] for u in units})
        write_results_md(results, out_dir / "RESULTS.md",
                         {"n_units": len(units), "n_folds": n_folds, "budget": budget})
        print(f"[eval] wrote {out_dir / 'RESULTS.md'}", flush=True)

    main()
