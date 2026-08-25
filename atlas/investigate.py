"""LLM-assisted attack-story reconstruction over a (lossy / repaired) provenance graph.

Pipeline per scenario:
  1. seed from a symptom IOC (the highest-degree malicious node);
  2. extract a causal k-hop neighbourhood around the seed (benign noise + attack
     entities mixed), capped to fit a prompt;
  3. serialise it to a compact event list;
  4. ask Claude (via the Claude Code CLI `claude -p`, which uses the local
     subscription -- no API key) to reconstruct the attack as structured JSON
     (IOCs, entities, steps, ATT&CK Enterprise techniques);
  5. parse the JSON for the evaluation harness.

The LLM backend is Claude (default model: sonnet for the sweep, opus for the
headline runs). Calls are stateless and the model id is pinned so runs are
described reproducibly (LLM stochasticity is handled by reporting over seeds).
"""
from __future__ import annotations

import json
import random
import re
import subprocess
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

from torch_geometric.data import HeteroData


# ---- subgraph extraction -----------------------------------------------------

@dataclass
class SubGraph:
    seed: str
    nodes: dict[str, str]                       # name -> node type
    edges: list[tuple[str, str, str, float]]    # (src_name, rel, dst_name, time)
    node_is_mal: dict[str, bool] = field(default_factory=dict)


def _name_tables(data: HeteroData):
    """Build name->type, name->malicious, and a name-keyed edge list + adjacency."""
    ntype: dict[str, str] = {}
    is_mal: dict[str, bool] = {}
    for nt in data.node_types:
        names = data[nt].node_name
        y = data[nt].y_malicious
        for i in range(len(names)):
            nm = str(names[i]).lower()
            ntype[nm] = nt
            is_mal[nm] = float(y[i]) > 0.5
    edges: list[tuple[str, str, str, float]] = []
    adj: dict[str, list[str]] = defaultdict(list)
    for et in data.edge_types:
        s, r, d = et
        ei = data[et].edge_index
        t = data[et].edge_time if "edge_time" in data[et] else None
        sn, dn = data[s].node_name, data[d].node_name
        for j in range(ei.size(1)):
            su, dv = str(sn[int(ei[0, j])]).lower(), str(dn[int(ei[1, j])]).lower()
            tt = float(t[j]) if t is not None else 0.0
            edges.append((su, r, dv, tt))
            adj[su].append(dv)
            adj[dv].append(su)
    return ntype, is_mal, edges, adj


def pick_seed(data: HeteroData) -> str | None:
    """Symptom = highest-degree malicious node (deterministic)."""
    ntype, is_mal, edges, adj = _name_tables(data)
    mal_nodes = [n for n, m in is_mal.items() if m]
    if not mal_nodes:
        return None
    return max(mal_nodes, key=lambda n: len(adj.get(n, [])))


def extract_subgraph(data: HeteroData, seed: str, *, k: int = 2,
                     max_nodes: int = 60, max_edges: int = 120) -> SubGraph:
    """k-hop undirected neighbourhood around ``seed`` (capped). Caps keep the prompt
    bounded; edges incident to the seed/malicious nodes are kept preferentially."""
    ntype, is_mal, edges, adj = _name_tables(data)
    # BFS to collect node set
    seen = {seed}
    frontier = deque([(seed, 0)])
    while frontier and len(seen) < max_nodes:
        u, depth = frontier.popleft()
        if depth >= k:
            continue
        for w in adj.get(u, []):
            if w not in seen:
                seen.add(w)
                frontier.append((w, depth + 1))
                if len(seen) >= max_nodes:
                    break
    # edges with both endpoints inside the node set
    sub_edges = [(su, r, dv, t) for (su, r, dv, t) in edges if su in seen and dv in seen]
    # prefer edges touching the seed or a malicious node, then by time
    sub_edges.sort(key=lambda e: (not (e[0] == seed or e[2] == seed
                                       or is_mal.get(e[0]) or is_mal.get(e[2])), e[3]))
    sub_edges = sub_edges[:max_edges]
    used = {seed} | {e[0] for e in sub_edges} | {e[2] for e in sub_edges}
    nodes = {n: ntype.get(n, "?") for n in used}
    return SubGraph(seed=seed, nodes=nodes, edges=sorted(sub_edges, key=lambda e: e[3]),
                    node_is_mal={n: is_mal.get(n, False) for n in used})


# ---- serialization + prompt --------------------------------------------------

def serialize(sub: SubGraph) -> str:
    lines = [f"SEED (suspicious entity under investigation): {sub.seed}",
             f"\nENTITIES ({len(sub.nodes)}):"]
    for n, t in sorted(sub.nodes.items()):
        lines.append(f"  [{t}] {n}")
    lines.append(f"\nOBSERVED EVENTS ({len(sub.edges)}, time-ordered):")
    for su, r, dv, t in sub.edges:
        lines.append(f"  {su}  --{r}-->  {dv}")
    return "\n".join(lines)


_PROMPT = """You are a digital-forensics analyst reconstructing an intrusion from host \
provenance (audit) data. Below is a provenance subgraph extracted around a suspicious \
entity. Some events may be MISSING because audit pipelines drop records under load and \
at process termination -- infer the most likely attack chain from what is present.

{body}

Reconstruct the attack. Respond with ONLY a JSON object, no prose, of the form:
{{"iocs": ["..."], "entities": ["..."], "steps": [["subject","relation","object"], ...], \
"techniques": ["T1059", "..."]}}
where:
- "iocs": the malicious indicators (domains, IPs, malicious files/processes) you identify;
- "entities": all entities you believe are part of the attack;
- "steps": the causal attack steps as [subject, relation, object] using the relations shown;
- "techniques": MITRE ATT&CK ENTERPRISE technique IDs you can justify from the evidence.
Use entity names exactly as written. Output the JSON only."""


def build_prompt(sub: SubGraph) -> str:
    return _PROMPT.format(body=serialize(sub))


# ---- Claude call (subscription, via claude -p) -------------------------------

@dataclass
class Story:
    iocs: set[str] = field(default_factory=set)
    entities: set[str] = field(default_factory=set)
    steps: set[tuple[str, str, str]] = field(default_factory=set)
    techniques: set[str] = field(default_factory=set)
    raw: str = ""
    ok: bool = False


def _extract_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _story_from(content: str) -> Story | None:
    """Parse a model reply into a Story, or None if it carries no JSON payload."""
    obj = _extract_json(content)
    if obj is None:
        return None
    norm = lambda xs: {str(x).strip().lower() for x in xs if str(x).strip()}
    steps = set()
    for s in obj.get("steps", []):
        if isinstance(s, (list, tuple)) and len(s) == 3:
            steps.add((str(s[0]).strip().lower(), str(s[1]).strip().lower(), str(s[2]).strip().lower()))
    return Story(iocs=norm(obj.get("iocs", [])), entities=norm(obj.get("entities", [])),
                 steps=steps, techniques={str(t).strip().upper() for t in obj.get("techniques", [])},
                 raw=content, ok=True)


# Exponential backoff (seconds) between retries; last value repeats. Sized so the
# TOTAL budget (~46 min at the default retries=10, before jitter) outlasts a whole
# observed throttle burst (~10 consecutive fast failures clearing within minutes);
# the old 5-retry/~230s budget did not, which corrupted the tail sweeps.
_BACKOFF = [5, 15, 30, 60, 120, 240, 480, 600]


def call_claude(prompt: str, model: str = "sonnet", timeout: int = 180,
                retries: int = 10) -> Story:
    """Run the prompt through `claude -p` (Claude Code subscription) and parse it.

    `claude -p` occasionally returns a *fast* error instead of a model reply --
    a transient rate-limit / API overload surfaced as ``is_error`` /
    ``api_error_status`` (or a non-zero exit). Observed in the wild as bursts of
    ~10 consecutive fast failures that clear within minutes. We retry such failures
    (and parse failures / timeouts) with exponential backoff whose total budget is
    sized to outlast a full burst, with jitter so retries don't re-hit the window
    edge in lockstep; each retry is logged so a stalled run is visible in the log.
    A missing ``claude`` binary is fatal (no point retrying). Returns the best
    Story; ``ok`` is True only on a parsed reply.
    """
    last = Story(raw="<no attempt>")
    for attempt in range(retries + 1):
        failed = False
        why = ""
        try:
            proc = subprocess.run(
                ["claude", "-p", prompt, "--model", model, "--output-format", "json"],
                capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError as e:
            return Story(raw=f"<claude not found: {e}>")
        except subprocess.TimeoutExpired as e:
            last = Story(raw=f"<timeout: {e}>"); failed = True; why = f"timeout>{timeout}s"
        else:
            out = proc.stdout.strip()
            content = out
            wrapped = None
            try:
                wrapped = json.loads(out)
            except json.JSONDecodeError:
                pass
            if isinstance(wrapped, dict):
                content = wrapped.get("result") or out
                if wrapped.get("is_error") or wrapped.get("api_error_status") \
                        or (wrapped.get("subtype") not in (None, "success")):
                    failed = True; why = f"api error: {str(content)[:80]!r}"
            if proc.returncode != 0 or not content.strip():
                failed = True
                why = why or f"exit={proc.returncode}: {str(proc.stderr or content)[:80]!r}"
            if not failed:
                story = _story_from(content)
                if story is not None:
                    return story
                failed = True; why = "reply carried no JSON payload"
            last = Story(raw=content or last.raw)
        if attempt < retries:
            delay = _BACKOFF[min(attempt, len(_BACKOFF) - 1)]
            delay *= 0.75 + 0.5 * random.random()
            print(f"    [claude retry {attempt + 1}/{retries}] {why}; backoff {delay:.0f}s",
                  flush=True)
            time.sleep(delay)
    return last


def investigate(data: HeteroData, *, model: str = "sonnet", k: int = 2,
                max_nodes: int = 60, max_edges: int = 120,
                seed: str | None = None) -> tuple[Story, SubGraph | None]:
    seed = seed or pick_seed(data)
    if seed is None:
        return Story(raw="<no malicious seed>"), None
    sub = extract_subgraph(data, seed, k=k, max_nodes=max_nodes, max_edges=max_edges)
    story = call_claude(build_prompt(sub), model=model)
    return story, sub
