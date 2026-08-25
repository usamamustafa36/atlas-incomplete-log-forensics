"""Find a tail p that degrades the seed-neighbourhood without annihilating it.
For each p: how many units keep a non-empty neighbourhood, mean edges the LLM sees,
mean surviving malicious-incident edges."""
import json
from pathlib import Path
import torch
import statistics as st
from atlas.investigate import pick_seed, extract_subgraph, _name_tables
from atlas.loss import apply_loss

runs = Path("runs/atlas")
man = json.loads((runs / "manifest.json").read_text())

def mal_edge_count(data):
    ntype, is_mal, edges, adj = _name_tables(data)
    return sum(1 for (su, r, dv, t) in edges if is_mal.get(su) or is_mal.get(dv))

# cache seeds + complete baselines
units = []
for u in man["units"]:
    d = torch.load(runs / u["pt"], weights_only=False)
    seed = pick_seed(d)
    if seed is None:
        continue
    sub_c = extract_subgraph(d, seed, k=2, max_nodes=60, max_edges=120)
    units.append((u["unit_id"], d, seed, len(sub_c.edges), mal_edge_count(d)))

print(f"complete: mean seed-nbr edges={st.mean(x[3] for x in units):.1f}  "
      f"mean mal edges={st.mean(x[4] for x in units):.0f}\n")
print(f"{'p':>5s} | {'nonempty/16':>11s} | {'mean sub_edges':>14s} | {'mean mal survive':>16s} | {'mean %mal kept':>14s}")
for p in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
    subs, mals, pcts, nonempty = [], [], [], 0
    for uid, d, seed, _, mal_c in units:
        r = apply_loss(d, "tail", p=p, seed=0)
        sub_l = extract_subgraph(r.lossy, seed, k=2, max_nodes=60, max_edges=120)
        mal_l = mal_edge_count(r.lossy)
        subs.append(len(sub_l.edges)); mals.append(mal_l); pcts.append(100*mal_l/max(mal_c,1))
        if len(sub_l.edges) > 0:
            nonempty += 1
    print(f"{p:>5.2f} | {nonempty:>9d}/16 | {st.mean(subs):>14.1f} | {st.mean(mals):>16.0f} | {st.mean(pcts):>13.1f}%")
