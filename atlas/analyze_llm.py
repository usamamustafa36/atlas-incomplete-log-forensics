"""Reproducible honest analysis of the RQ1/RQ2 LLM sweep(s).

Reads one or more `rows.json` produced by `atlas.llm_eval` and prints, per
(condition, loss):
  * a DATA-VALIDITY table -- how many units returned no parseable LLM output
    (ok=False). `claude -p` throttling shows up as bursts of ~10 consecutive
    failures; rows with many failures are NOT trustworthy and must be re-run.
  * paired per-unit RQ2 stats (repaired - lossy): mean delta, sign breakdown,
    bootstrap 95% CI, two-sided sign test -- computed BOTH over all units
    (failure counted as 0 recall, the conservative view) and over 'live' units
    only (ok=True for both lossy and repaired), so the gap between the two is
    explicit rather than hidden (llm_eval's own summary silently drops failures).

Usage:
  CUDA_VISIBLE_DEVICES="" .venv/bin/python -m atlas.analyze_llm \
      runs/atlas/llm/rows.json runs/atlas/llm_tail_p15/rows.json
"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np


def _load(paths):
    rows = []
    for p in paths:
        for r in json.loads(Path(p).read_text()):
            r["_src"] = Path(p).parent.name
            rows.append(r)
    return rows


def validity(rows):
    print("=== DATA VALIDITY (ok=False = no parseable LLM reply; throttling artefact if bursty) ===")
    keys = sorted({(r["_src"], r["condition"], r["loss"]) for r in rows})
    for src, cond, loss in keys:
        sub = [r for r in rows if r["_src"] == src and r["condition"] == cond and r["loss"] == loss]
        nfail = sum(1 for r in sub if not r.get("ok", True))
        flag = "  <-- UNTRUSTWORTHY" if nfail > 2 else ""
        print(f"  [{src}] {cond:9s} {loss:8s}: {nfail:2d}/{len(sub)} failed{flag}")


def _boot_ci(d, n=10000, seed=0):
    if len(d) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _sign_p(pos, neg):
    nz = pos + neg
    if not nz:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(comb(nz, i) for i in range(k + 1)) / 2 ** nz)


def _paired(rows, src, loss, field, live_only):
    def ok(r):
        return r.get("ok", True) if live_only else True
    lossy = {r["unit"]: r[field] for r in rows
             if r["_src"] == src and r["condition"] == "lossy" and r["loss"] == loss and ok(r)}
    rep = {r["unit"]: r[field] for r in rows
           if r["_src"] == src and r["condition"] == "repaired" and r["loss"] == loss and ok(r)}
    units = sorted(set(lossy) & set(rep))
    d = np.array([rep[u] - lossy[u] for u in units])
    lo = np.array([lossy[u] for u in units]); rp = np.array([rep[u] for u in units])
    return d, lo, rp


def rq2(rows):
    print("\n=== RQ2 paired (repaired - lossy), per condition ===")
    keys = sorted({(r["_src"], r["loss"]) for r in rows
                   if r["condition"] in ("lossy", "repaired") and r["loss"] != "none"})
    for src, loss in keys:
        print(f"\n[{src}] loss={loss}")
        for field in ("technique_recall", "ioc_recall", "entity_recall"):
            for tag, live in (("all (fail=0)", False), ("live only ", True)):
                d, lo, rp = _paired(rows, src, loss, field, live)
                if len(d) == 0:
                    print(f"  {field:17s} [{tag}] n=0"); continue
                pos = int((d > 1e-9).sum()); neg = int((d < -1e-9).sum()); zero = len(d) - pos - neg
                lo_ci, hi_ci = _boot_ci(d)
                print(f"  {field:17s} [{tag}] n={len(d):2d}  {lo.mean():.3f}->{rp.mean():.3f}  "
                      f"d={d.mean():+.3f} CI[{lo_ci:+.3f},{hi_ci:+.3f}] "
                      f"+{pos}/-{neg}/0={zero} p={_sign_p(pos, neg):.3f}")


def rq1(rows):
    print("\n=== RQ1 (complete ceiling vs lossy), live-only means ===")
    comp = {f: np.mean([r[f] for r in rows if r["condition"] == "complete" and r.get("ok", True)])
            for f in ("ioc_recall", "technique_recall", "entity_recall")}
    print(f"  complete: IOC={comp['ioc_recall']:.3f} tech={comp['technique_recall']:.3f} "
          f"ent={comp['entity_recall']:.3f}")
    keys = sorted({(r["_src"], r["loss"]) for r in rows if r["condition"] == "lossy" and r["loss"] != "none"})
    for src, loss in keys:
        sub = [r for r in rows if r["_src"] == src and r["condition"] == "lossy"
               and r["loss"] == loss and r.get("ok", True)]
        if not sub:
            continue
        m = {f: np.mean([r[f] for r in sub]) for f in ("ioc_recall", "technique_recall", "entity_recall")}
        print(f"  [{src}] lossy {loss:8s} (n_live={len(sub):2d}): IOC={m['ioc_recall']:.3f} "
              f"tech={m['technique_recall']:.3f} ent={m['entity_recall']:.3f}")


if __name__ == "__main__":
    paths = sys.argv[1:] or ["runs/atlas/llm/rows.json", "runs/atlas/llm_tail_p15/rows.json"]
    rows = _load(paths)
    validity(rows)
    rq1(rows)
    rq2(rows)
