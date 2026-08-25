# Attack Investigation on Incomplete Host Logs

An empirical study on the **ATLAS** dataset: how much of an attack investigation survives when the
host logs are incomplete, and how much of it a graph neural network can put back.

Real audit pipelines lose events — buffers overflow, rotation drops the tail, collectors restart.
When that happens on a live incident you cannot tell what you are missing, because the missing part
is missing. So here the loss is **inflicted deliberately**, which makes the ground truth of exactly
which edges were removed known and the recovery measurable.

## Method

1. **Ingest.** Provenance graphs are built from the ATLAS corpus of real intrusions — 10 scenarios,
   16 experimental units, 7 node types, 16 relation types.
2. **Damage.** Edges are deleted in three patterns that mirror how real pipelines fail: **burst**
   (a collector stall), **tail** (rotation drops the end), **uniform** (random sampling loss).
3. **Reconstruct.** An NBFNet link predictor — conditional path-based message passing, not a pairwise
   MLP — proposes the deleted edges, against a learned R-GCN/CompGCN baseline and a non-learned
   Adamic-Adar floor.
4. **Map.** A fixed-rule ATT&CK Enterprise mapper runs over the malicious attack subgraph, with
   temperature calibration.
5. **Evaluate.** Leave-one-scenario-out over 10 folds, with effect sizes and bootstrap intervals.

## Results

**Edge completion.** NBFNet reaches MRR **0.41–0.60** and beats the learned baseline in **all four**
loss conditions (ΔMRR +0.069 … +0.283, every bootstrap CI excluding zero, Cohen's d 0.73–2.15).

**ATT&CK technique recall on the malicious subgraph**, lossy → reconstructed:

| condition | recall |
|---|---|
| tail | 0.53 → **0.70** |
| burst | +0.03 |
| uniform | +0.05 |
| ceiling | +0.07 |

Precision stays 1.0. Temperature calibration helps most on tail (ECE 0.305 → 0.222).

Tail loss is both the most damaging pattern and the most recoverable one, which is the useful result:
the end of a log is where the attack usually is, and it is also the part with the most surrounding
context to reconstruct from.

## The caveat that belongs at the top, not the bottom

**A non-learned Adamic-Adar baseline beats both learned models on raw MRR in every condition.**

That is reported here rather than buried. Two things are true about it:

- The learned models are budget-limited — dimension 32, 150 steps, CPU — and NBFNet is featureless.
  A fair-budget comparison has not been run.
- Raw MRR is not the objective. The value of the GNN is relation-typed, calibrated prediction feeding
  the ATT&CK recovery downstream, which is the number an investigator actually cares about.

Both of those are arguments, not evidence. Until the fair-budget run exists, Adamic-Adar winning on
MRR stands as reported.

## Layout

```
atlas/
  batch_ingest.py   all 16 units -> graph tensors + manifest
  loss.py           burst / tail / uniform deletion with exact removed-edge ground truth
  model.py          NBFNet, R-GCN/CompGCN baseline, Adamic-Adar floor, k-hop negatives
  mapper.py         fixed-rule ATT&CK Enterprise mapper + temperature calibration
  eval.py           leave-one-scenario-out, effect sizes, writes RESULTS.md
  investigate.py    end-to-end investigation driver
  story.py          narrative reconstruction from a surviving graph
runs/results/       evaluation outputs
```

## Reproducing

```bash
pip install -e .
CUDA_VISIBLE_DEVICES="" python -m atlas.eval --steps 150
```

Roughly 45 minutes on CPU. Output lands in `runs/results/`.

The ATLAS corpus is not redistributed here; it is available from its original authors.

## Limitations

- **Incomplete evidence is not corrupted evidence.** This models a lossy pipeline, not an adversary
  who actively poisons or fabricates log entries. The measurement apparatus transfers — paired
  complete/damaged graphs, known ground truth, ATT&CK recall as the score — but swapping deletion for
  adversarial injection is a real extension, not a relabelling.
- Learned models are budget-limited, as above.
- ATT&CK mapping is fixed-rule, not learned.

## License

MIT — see `LICENSE`.
