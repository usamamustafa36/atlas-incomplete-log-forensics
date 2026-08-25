"""Stage 3 -- reconstruction models for forensic edge completion.

Three scorers for the held-out (removed) edges, of increasing strength:

  1. ``adamic_adar_scores`` -- non-learned common-neighbour heuristic. The trivial
     structure-only FLOOR (context only); reported, never the headline comparator.

  2. ``HeteroLinkBaseline`` -- a *learned* relational GCN (CompGCN-style: per-relation
     diagonal composition, mean aggregation) that encodes the lossy graph ONCE into
     node embeddings, scored with a DistMult decoder. Uses node features. This is the
     real learned baseline the uplift is measured against (addresses the prior
     thesis' weakness of comparing only to a feature-blind heuristic).

  3. ``NBFNet`` -- a genuine Neural Bellman-Ford Network: for a query (head, relation)
     it seeds the head with the query-relation embedding and runs L layers of
     relation-aware (DistMult) conditional message passing -- a learned generalized
     Bellman-Ford over PATHS -- then scores each candidate tail from its conditioned
     representation. This is real path aggregation, NOT a pairwise MLP (addresses the
     prior thesis' "NBFNet titled but not built" weakness). Featureless by design,
     as in the original NBFNet.

Negatives are k-hop PLAUSIBLE nodes of the correct destination type (not random
nodes), so MRR/Hits are not inflated by trivially-wrong candidates (addresses the
prior thesis' random-negative weakness).

CPU-only (run with CUDA_VISIBLE_DEVICES=""). Budgets (dim, layers, steps, batch,
negatives, k) are deliberately modest so the full leave-one-scenario-out sweep
finishes on one machine; this is stated as a limitation, not hidden.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData

EdgeType = tuple[str, str, str]


# ============================================================================
# Homogenization: typed HeteroData -> single global multigraph for propagation
# ============================================================================

@dataclass
class Homo:
    x: torch.Tensor                       # [N, F] node features (global order)
    node_type: torch.Tensor              # [N] type id 0..T-1
    type_names: list[str]
    offset: dict[str, int]               # node type -> global start index
    n_nodes: int
    edge_index: torch.Tensor             # [2, Eh] directed, WITH inverse edges
    edge_rel: torch.Tensor               # [Eh] relation id (base 0..R-1, inverse R..2R-1)
    n_base_rels: int
    rel_to_id: dict[EdgeType, int]
    indeg: torch.Tensor                  # [N] in-degree over edge_index (for mean agg)
    type_ids: dict[str, torch.Tensor]    # node type -> LongTensor of global ids of that type
    neighbors: list[np.ndarray] = field(default_factory=list)  # undirected adj (global), for k-hop
    edge_time: torch.Tensor = field(default_factory=lambda: torch.zeros(0))  # [Eh] normalised ts, aligned to edge_index


def homogenize(data: HeteroData) -> Homo:
    type_names = list(data.node_types)
    offset: dict[str, int] = {}
    feats, ntype_ids = [], []
    n = 0
    for tid, nt in enumerate(type_names):
        offset[nt] = n
        x = data[nt].x
        feats.append(x)
        ntype_ids.append(torch.full((x.size(0),), tid, dtype=torch.long))
        n += x.size(0)
    x = torch.cat(feats, 0) if feats else torch.zeros((0, 1))
    node_type = torch.cat(ntype_ids, 0) if ntype_ids else torch.zeros((0,), dtype=torch.long)

    rel_to_id: dict[EdgeType, int] = {et: i for i, et in enumerate(data.edge_types)}
    R = len(rel_to_id)
    src_all, dst_all, rel_all = [], [], []
    und_pairs = []
    time_all = []
    for et in data.edge_types:
        s, _, d = et
        ei = data[et].edge_index
        if ei.numel() == 0:
            continue
        su = ei[0] + offset[s]
        dv = ei[1] + offset[d]
        rid = rel_to_id[et]
        t = data[et].edge_time.to(torch.float32) if "edge_time" in data[et] \
            else torch.zeros(ei.size(1), dtype=torch.float32)
        src_all.append(su); dst_all.append(dv); rel_all.append(torch.full((ei.size(1),), rid, dtype=torch.long))
        # inverse relation (distinct id) -- NBFNet propagates both directions
        src_all.append(dv); dst_all.append(su); rel_all.append(torch.full((ei.size(1),), rid + R, dtype=torch.long))
        time_all.append(t); time_all.append(t)   # forward + inverse share the timestamp
        und_pairs.append(torch.stack([su, dv]))
        und_pairs.append(torch.stack([dv, su]))

    if src_all:
        edge_index = torch.stack([torch.cat(src_all), torch.cat(dst_all)])
        edge_rel = torch.cat(rel_all)
        edge_time = torch.cat(time_all)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_rel = torch.zeros((0,), dtype=torch.long)
        edge_time = torch.zeros((0,), dtype=torch.float32)
    # normalise timestamps to [0,1] per graph (constant/absent -> zeros)
    if edge_time.numel():
        tmin = edge_time.min()
        tspan = edge_time.max() - tmin
        edge_time = (edge_time - tmin) / tspan if float(tspan) > 0 else torch.zeros_like(edge_time)

    indeg = torch.zeros(n)
    if edge_index.numel():
        indeg.index_add_(0, edge_index[1], torch.ones(edge_index.size(1)))

    type_ids = {nt: (node_type == tid).nonzero(as_tuple=False).flatten()
                for tid, nt in enumerate(type_names)}

    # undirected adjacency (global) for k-hop negative sampling
    neighbors: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(n)]
    if und_pairs:
        up = torch.cat(und_pairs, 1).numpy()
        order = np.argsort(up[0], kind="stable")
        su_s, dv_s = up[0][order], up[1][order]
        # group destinations by source
        uniq, starts = np.unique(su_s, return_index=True)
        starts = list(starts) + [len(su_s)]
        for i, u in enumerate(uniq):
            neighbors[u] = np.unique(dv_s[starts[i]:starts[i + 1]])

    return Homo(x=x, node_type=node_type, type_names=type_names, offset=offset, n_nodes=n,
                edge_index=edge_index, edge_rel=edge_rel, n_base_rels=R, rel_to_id=rel_to_id,
                indeg=indeg, type_ids=type_ids, neighbors=neighbors, edge_time=edge_time)


def khop_pool(homo: Homo, head: int, k: int) -> np.ndarray:
    """Global ids reachable from ``head`` within k undirected hops (excludes head)."""
    seen = {head}
    frontier = {head}
    for _ in range(k):
        nxt = set()
        for u in frontier:
            nbrs = homo.neighbors[u]
            for w in nbrs:
                if w not in seen:
                    seen.add(int(w)); nxt.add(int(w))
        frontier = nxt
        if not frontier:
            break
    seen.discard(head)
    return np.fromiter(seen, dtype=np.int64) if seen else np.empty(0, dtype=np.int64)


# ============================================================================
# A training/eval sample: lossy graph + its removed positives
# ============================================================================

@dataclass
class GraphSample:
    homo: Homo
    positives: list[tuple[int, int, int]]   # (head_global, base_rel_id, tail_global)
    dst_type_of_rel: dict[int, str]         # base_rel_id -> destination node type
    true_tails: dict[tuple[int, int], set]  # (head, rel) -> set of tails present in lossy+removed
    unit_id: str = ""
    scenario_id: str = ""


def build_sample(lossy: HeteroData, removed: dict[EdgeType, torch.Tensor]) -> GraphSample:
    homo = homogenize(lossy)
    positives: list[tuple[int, int, int]] = []
    dst_type_of_rel: dict[int, str] = {}
    true_tails: dict[tuple[int, int], set] = {}
    # tails already present in the lossy graph (to exclude from negatives)
    for et in lossy.edge_types:
        s, _, d = et
        rid = homo.rel_to_id[et]
        dst_type_of_rel[rid] = d
        ei = lossy[et].edge_index
        for j in range(ei.size(1)):
            h = int(ei[0, j]) + homo.offset[s]
            t = int(ei[1, j]) + homo.offset[d]
            true_tails.setdefault((h, rid), set()).add(t)
    for et, ei in removed.items():
        s, _, d = et
        rid = homo.rel_to_id[et]
        dst_type_of_rel[rid] = d
        for j in range(ei.size(1)):
            h = int(ei[0, j]) + homo.offset[s]
            t = int(ei[1, j]) + homo.offset[d]
            positives.append((h, rid, t))
            true_tails.setdefault((h, rid), set()).add(t)
    return GraphSample(homo=homo, positives=positives, dst_type_of_rel=dst_type_of_rel,
                       true_tails=true_tails,
                       unit_id=getattr(lossy, "unit_id", ""), scenario_id=getattr(lossy, "scenario_id", ""))


def sample_candidates(sample: GraphSample, batch_pos: list[tuple[int, int, int]],
                      n_neg: int, k: int, rng: np.random.Generator):
    """Build [B, 1+n_neg] candidate matrix (col 0 = true tail) with k-hop plausible
    negatives of the correct destination type."""
    homo = sample.homo
    heads, qrels, cand = [], [], []
    for (h, rid, t) in batch_pos:
        dtype = sample.dst_type_of_rel[rid]
        type_pool = homo.type_ids[dtype].numpy()
        kh = khop_pool(homo, h, k)
        if kh.size:
            tmask = homo.node_type[torch.from_numpy(kh)].numpy() == homo.type_names.index(dtype)
            pool = kh[tmask]
        else:
            pool = np.empty(0, dtype=np.int64)
        excl = sample.true_tails.get((h, rid), set())
        pool = np.array([x for x in pool if x not in excl], dtype=np.int64)
        if pool.size < n_neg:  # backfill with random of correct type
            extra = type_pool[~np.isin(type_pool, list(excl))]
            if extra.size:
                need = n_neg - pool.size
                pool = np.concatenate([pool, rng.choice(extra, size=min(need, extra.size),
                                                        replace=extra.size < need)])
        if pool.size == 0:
            pool = np.array([t], dtype=np.int64)  # degenerate; skip-safe
        negs = rng.choice(pool, size=n_neg, replace=pool.size < n_neg)
        heads.append(h); qrels.append(rid)
        cand.append(np.concatenate([[t], negs]))
    return (torch.tensor(heads, dtype=torch.long),
            torch.tensor(qrels, dtype=torch.long),
            torch.tensor(np.stack(cand), dtype=torch.long))


# ============================================================================
# NBFNet (conditional, path-based)
# ============================================================================

class NBFNet(nn.Module):
    def __init__(self, dim: int, n_base_rels: int, n_layers: int = 3):
        super().__init__()
        self.dim = dim
        n_all_rels = 2 * n_base_rels
        self.query_emb = nn.Embedding(n_base_rels, dim)          # boundary init per query relation
        self.rel_vec = nn.Parameter(0.1 * torch.randn(n_all_rels, dim))  # DistMult message per edge relation
        self.update = nn.ModuleList([nn.Linear(2 * dim, dim) for _ in range(n_layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_layers)])
        self.score_mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.n_layers = n_layers

    def forward(self, homo: Homo, heads: torch.Tensor, qrels: torch.Tensor,
                cand: torch.Tensor) -> torch.Tensor:
        B = heads.size(0)
        N = homo.n_nodes
        src, dst, rel = homo.edge_index[0], homo.edge_index[1], homo.edge_rel
        H0 = torch.zeros(B, N, self.dim)
        H0[torch.arange(B), heads] = self.query_emb(qrels)
        H = H0
        denom = homo.indeg.clamp(min=1).view(1, N, 1)
        rel_msg = self.rel_vec[rel]                               # [Eh, dim]
        for l in range(self.n_layers):
            m = H.index_select(1, src) * rel_msg.unsqueeze(0)    # [B, Eh, dim]
            agg = torch.zeros(B, N, self.dim)
            agg.index_add_(1, dst, m)
            agg = agg / denom
            H = self.norm[l](F.relu(self.update[l](torch.cat([H, agg], -1)))) + H0
        gathered = H[torch.arange(B).unsqueeze(1), cand]          # [B, C, dim]
        return self.score_mlp(gathered).squeeze(-1)              # [B, C]


# ============================================================================
# Time-aware heterogeneous-attention NBFNet (Objective 2 headline model)
# ============================================================================

class TimeHeteroNBFNet(nn.Module):
    """The NBFNet backbone augmented with the two components the plain ``NBFNet``
    omits, so the model matches the TH-1 (Obj 2):

      * a **SeHGNN-style semantic-attention encoder** over NODE FEATURES -- per
        relation type it mean-aggregates projected neighbour features, then a learned
        single-query attention pools across the relation types -> ``Z`` [N, dim];
      * a **Time2Vec encoding** of each edge's normalised timestamp, added to the
        DistMult relation message so path propagation is genuinely time-aware.

    The conditional, query-seeded path aggregation of NBFNet is preserved (each layer
    consumes ``[H, agg, Z]``), so this is still a real Neural Bellman-Ford, not a
    pairwise MLP. It consumes ``homo.x`` and ``homo.edge_time`` -- exactly the signal
    the non-learned Adamic-Adar floor cannot use.
    """

    def __init__(self, in_dim: int, dim: int, n_base_rels: int, n_layers: int = 3):
        super().__init__()
        self.dim = dim
        n_all_rels = 2 * n_base_rels
        # -- semantic-attention feature encoder --
        self.feat_in = nn.Linear(in_dim, dim)
        self.rel_enc = nn.Parameter(0.1 * torch.randn(n_all_rels, dim))
        self.sem_query = nn.Parameter(0.1 * torch.randn(dim))
        self.self_enc = nn.Linear(dim, dim)
        # -- NBFNet propagation --
        self.query_emb = nn.Embedding(n_base_rels, dim)
        self.rel_vec = nn.Parameter(0.1 * torch.randn(n_all_rels, dim))
        self.t_w = nn.Parameter(0.01 * torch.randn(dim))     # Time2Vec frequencies
        self.t_b = nn.Parameter(torch.zeros(dim))            # Time2Vec phases
        self.update = nn.ModuleList([nn.Linear(3 * dim, dim) for _ in range(n_layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_layers)])
        self.score_mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.n_layers = n_layers

    def time2vec(self, t: torch.Tensor) -> torch.Tensor:
        # t: [E] in [0,1] -> [E, dim]; component 0 linear, rest sinusoidal
        x = t.unsqueeze(-1) * self.t_w.unsqueeze(0) + self.t_b.unsqueeze(0)
        return torch.cat([x[:, :1], torch.sin(x[:, 1:])], dim=1)

    def encode(self, homo: Homo) -> torch.Tensor:
        """Per-relation neighbour mean of projected features, attention-pooled across
        relation types -> node context Z [N, dim]."""
        src, dst, rel = homo.edge_index[0], homo.edge_index[1], homo.edge_rel
        Xp = self.feat_in(homo.x)                              # [N, dim]
        N, R2 = homo.n_nodes, self.rel_enc.size(0)
        if src.numel() == 0:
            return self.self_enc(Xp)
        m = Xp[src] * self.rel_enc[rel]                        # [Eh, dim]
        idx = dst * R2 + rel                                   # flat (node, rel) slot
        agg = torch.zeros(N * R2, self.dim)
        agg.index_add_(0, idx, m)
        cnt = torch.zeros(N * R2)
        cnt.index_add_(0, idx, torch.ones(idx.size(0)))
        agg = (agg / cnt.clamp(min=1.0).unsqueeze(-1)).view(N, R2, self.dim)
        present = (cnt.view(N, R2) > 0)
        att_logits = (agg @ self.sem_query).masked_fill(~present, float("-inf"))
        att = torch.nan_to_num(torch.softmax(att_logits, dim=1), nan=0.0)   # [N, R2]
        Z = (att.unsqueeze(-1) * agg).sum(1)                  # [N, dim]
        return Z + self.self_enc(Xp)

    def forward(self, homo: Homo, heads: torch.Tensor, qrels: torch.Tensor,
                cand: torch.Tensor) -> torch.Tensor:
        B, N = heads.size(0), homo.n_nodes
        src, dst, rel = homo.edge_index[0], homo.edge_index[1], homo.edge_rel
        Z = self.encode(homo)                                  # [N, dim]
        H0 = torch.zeros(B, N, self.dim)
        H0[torch.arange(B), heads] = self.query_emb(qrels)
        H = H0
        denom = homo.indeg.clamp(min=1).view(1, N, 1)
        rel_msg = self.rel_vec[rel] + self.time2vec(homo.edge_time)     # [Eh, dim]
        Zb = Z.unsqueeze(0).expand(B, N, self.dim)
        for l in range(self.n_layers):
            m = H.index_select(1, src) * rel_msg.unsqueeze(0)          # [B, Eh, dim]
            agg = torch.zeros(B, N, self.dim)
            agg.index_add_(1, dst, m)
            agg = agg / denom
            H = self.norm[l](F.relu(self.update[l](torch.cat([H, agg, Zb], -1)))) + H0
        gathered = H[torch.arange(B).unsqueeze(1), cand]              # [B, C, dim]
        return self.score_mlp(gathered).squeeze(-1)                   # [B, C]


# ============================================================================
# Learned relational-GCN baseline (encode once + DistMult)
# ============================================================================

class HeteroLinkBaseline(nn.Module):
    def __init__(self, in_dim: int, dim: int, n_base_rels: int, n_layers: int = 2):
        super().__init__()
        n_all_rels = 2 * n_base_rels
        self.lin_in = nn.Linear(in_dim, dim)
        self.rel_comp = nn.Parameter(0.1 * torch.randn(n_all_rels, dim))   # composition vectors
        self.self_w = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n_layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_layers)])
        self.dec = nn.Parameter(0.1 * torch.randn(n_base_rels, dim))       # DistMult decoder
        self.n_layers = n_layers

    def encode(self, homo: Homo) -> torch.Tensor:
        src, dst, rel = homo.edge_index[0], homo.edge_index[1], homo.edge_rel
        Z = self.lin_in(homo.x)
        denom = homo.indeg.clamp(min=1).view(-1, 1)
        for l in range(self.n_layers):
            m = Z[src] * self.rel_comp[rel]
            agg = torch.zeros_like(Z)
            agg.index_add_(0, dst, m)
            agg = agg / denom
            Z = self.norm[l](F.relu(self.self_w[l](Z) + agg))
        return Z

    def forward(self, homo: Homo, heads: torch.Tensor, qrels: torch.Tensor,
                cand: torch.Tensor) -> torch.Tensor:
        Z = self.encode(homo)
        zu = Z[heads]                       # [B, dim]
        dec = self.dec[qrels]               # [B, dim]
        zc = Z[cand]                        # [B, C, dim]
        return ((zu * dec).unsqueeze(1) * zc).sum(-1)   # [B, C]


# ============================================================================
# Non-learned heuristic floor (Adamic-Adar over undirected lossy graph)
# ============================================================================

def adamic_adar_scores(homo: Homo, heads: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    deg = homo.indeg.numpy() + 1.0
    nbr = homo.neighbors
    B, C = cand.size()
    out = torch.zeros(B, C)
    for b in range(B):
        h = int(heads[b])
        hn = set(nbr[h].tolist())
        for c in range(C):
            v = int(cand[b, c])
            common = hn.intersection(nbr[v].tolist())
            out[b, c] = float(sum(1.0 / np.log(deg[w] + 1e-9) for w in common if deg[w] > 1.0))
    return out


# ============================================================================
# Training (one fold) + ranking evaluation
# ============================================================================

def train_model(model: nn.Module, train_samples: list[GraphSample], *, steps: int,
                batch: int, n_neg: int, k: int, lr: float = 5e-3, seed: int = 0,
                log_every: int = 50) -> nn.Module:
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    samples = [s for s in train_samples if s.positives]
    if not samples:
        return model
    model.train()
    for step in range(steps):
        s = samples[rng.integers(len(samples))]
        pos = [s.positives[i] for i in rng.integers(len(s.positives), size=min(batch, len(s.positives)))]
        heads, qrels, cand = sample_candidates(s, pos, n_neg, k, rng)
        scores = model(s.homo, heads, qrels, cand)          # [B, 1+n_neg]
        target = torch.zeros(scores.size(0), dtype=torch.long)  # col 0 is the true tail
        loss = F.cross_entropy(scores, target)
        opt.zero_grad(); loss.backward(); opt.step()
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(f"      step {step:4d}/{steps}  loss={loss.item():.4f}", flush=True)
    return model


@torch.no_grad()
def rank_eval(scorer, sample: GraphSample, *, n_neg: int, k: int, max_queries: int,
              seed: int = 0):
    """Rank each positive against k-hop negatives. Returns Hits@1/3/10, MRR and the
    raw positive scores + a matched negative score (for P/R/F1 thresholding)."""
    rng = np.random.default_rng(seed)
    pos = sample.positives
    if not pos:
        return None
    if len(pos) > max_queries:
        pos = [pos[i] for i in rng.choice(len(pos), size=max_queries, replace=False)]
    ranks, pos_scores, neg_scores = [], [], []
    for i in range(0, len(pos), 64):
        chunk = pos[i:i + 64]
        heads, qrels, cand = sample_candidates(sample, chunk, n_neg, k, rng)
        if callable(getattr(scorer, "forward", None)) and isinstance(scorer, nn.Module):
            scorer.eval()
            sc = scorer(sample.homo, heads, qrels, cand)
        else:  # heuristic callable
            sc = scorer(sample.homo, heads, cand)
        # rank of the true tail (col 0); higher score = better. Ties get MID-RANK
        # credit: optimistic ties (only counting strict >) hand rank 1 to scorers
        # that emit mass-tied scores (AA's zero-common-neighbour 0.0s, plain NBFNet's
        # constant unreached-node scores) and inflated their MRR 2-10x vs fair.
        greater = (sc > sc[:, :1]).sum(dim=1).float()
        ties = (sc == sc[:, :1]).sum(dim=1).float() - 1.0   # tied negatives (excl. col 0 itself)
        order = greater + 0.5 * ties + 1.0
        ranks.append(order)
        pos_scores.append(sc[:, 0])
        neg_scores.append(sc[:, 1:].max(dim=1).values)
    ranks = torch.cat(ranks).float()
    pos_scores = torch.cat(pos_scores)
    neg_scores = torch.cat(neg_scores)
    return {
        "n": int(ranks.numel()),
        "mrr": float((1.0 / ranks).mean()),
        "hits@1": float((ranks <= 1).float().mean()),
        "hits@3": float((ranks <= 3).float().mean()),
        "hits@10": float((ranks <= 10).float().mean()),
        "pos_scores": pos_scores,
        "neg_scores": neg_scores,
    }
