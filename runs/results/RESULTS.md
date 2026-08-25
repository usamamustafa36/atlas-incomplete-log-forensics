# ATLAS forensic-reconstruction results

_Generated 2026-07-06 on the ATLAS corpus (16 units / 10 scenario folds, leave-one-scenario-out). Budget: steps=120 batch=16 neg=50 k=2 dim=32 L_nbf=3 L_base=2 eval_q=250._

> **Scope/caveats.** Loss is injected and its rate swept, not measured from real lossy captures; uniform-random is the contrast model. The headline model **T-NBF** is a time-aware heterogeneous-attention NBFNet (conditional path aggregation + a SeHGNN-style semantic-attention encoder over node features + a Time2Vec edge-time encoding); the baseline is a learned relational GCN, `plain-NBF` (when shown) is the featureless NBFNet ablation, and Adamic-Adar is a non-learned heuristic floor (context only). Negatives are k-hop plausible nodes of the correct type. ATT&CK technique recall is over the malicious attack subgraph using a fixed transparent rule mapper (a proxy, not analyst-labelled); reconstruction adds T-NBF's top-1 predicted malicious edges. The `tail` model removes a contiguous time suffix, so its recoverability is partly definitional.

## Edge completion (MRR / Hits@1 / Hits@10)

| loss | drop | T-NBF MRR | Baseline MRR | AdamicAdar MRR | plain-NBF MRR | T-NBF H@1 | T-NBF H@10 |
|---|---|---|---|---|---|---|---|
| burst | 0.30 | 0.349 | 0.266 | 0.079 | 0.351 | 0.239 | 0.585 |
| tail | 0.15 | 0.453 | 0.327 | 0.052 | 0.433 | 0.348 | 0.685 |
| uniform | 0.30 | 0.335 | 0.274 | 0.110 | 0.307 | 0.224 | 0.566 |
| ceiling_uniform10 | 0.10 | 0.381 | 0.324 | 0.125 | 0.364 | 0.261 | 0.627 |

## Uplift: T-NBF vs learned baseline (paired per unit)

| loss | ΔMRR | Cohen's d | Vargha Â12 | bootstrap 95% CI |
|---|---|---|---|---|
| burst | +0.084 | 0.87 | 0.77 | [+0.045, +0.132] |
| tail | +0.126 | 1.04 | 0.72 | [+0.079, +0.192] |
| uniform | +0.061 | 0.86 | 0.71 | [+0.031, +0.098] |
| ceiling_uniform10 | +0.057 | 0.74 | 0.70 | [+0.020, +0.094] |

## ATT&CK Enterprise technique recall (malicious subgraph)

| loss | recall lossy | recall reconstructed | uplift | precision recon | ECE pre→post (T) |
|---|---|---|---|---|---|
| burst | 0.80 | 0.84 | +0.04 | 0.99 | 0.180→0.171 (T=1.20) |
| tail | 0.96 | 0.97 | +0.01 | 1.00 | 0.192→0.133 (T=0.40) |
| uniform | 0.82 | 0.87 | +0.05 | 1.00 | 0.157→0.157 (T=1.00) |
| ceiling_uniform10 | 0.91 | 0.94 | +0.04 | 1.00 | 0.146→0.144 (T=0.60) |

## Completion accuracy — P/R/F1 @ ceiling-derived threshold

_Threshold τ=-6.408 maximises F1 on the RQ1 ceiling (`ceiling_uniform10`), then applied unchanged to every condition (not re-tuned per condition). Scored on the headline T-NBF: each held-out positive vs its strongest k-hop negative._

| loss | precision | recall | F1 |
|---|---|---|---|
| burst | 0.500 | 0.999 | 0.666 |
| tail | 0.500 | 1.000 | 0.667 |
| uniform | 0.500 | 1.000 | 0.667 |
| ceiling_uniform10 | 0.491 | 0.962 | 0.650 |

## Honest reading

- **Uplift is over a learned model**, not a feature-blind heuristic, so a positive ΔMRR means the time-aware hetero-attention T-NBF beats a real GNN encoder, not a strawman. Keep the **Adamic-Adar** column in view: it is the non-learned floor, and the learned model earns its complexity only where it actually exceeds AA (features + edge-time are exactly what AA cannot use).
- **`tail` ≥ `burst` ≥ `uniform` recoverability** is expected: tail removes a contiguous suffix (near-definitionally recoverable), uniform destroys structure most. Report the drop fraction alongside every row.
- **ATT&CK uplift** measures recovery of *rule-detectable* attack techniques, not agreement with a human analyst. It is bounded by Hits@1 on malicious edges.
