"""Ground-truth attack-story parsing for the LLM-investigation study.

ATLAS ships, per scenario, a ``story_file_*`` that records the attack as an ordered
sequence of provenance events (entity, relation, entity, ...), plus a
``malicious_labels.txt`` of seed IOCs. We use these as the GROUND TRUTH an
LLM-generated attack story is graded against (IOC recall, attack-step coverage,
ATT&CK-technique recall, hallucination). The shipped ``attack_graph_*.dot`` is
ATLAS's *abstracted* subgraph (many leaf nodes collapsed to a "c" placeholder), so
it is a weaker GT and we do not rely on it.

The story_file is a flat whitespace-separated token stream; relation tokens come
from the fixed ATLAS vocabulary (``RELATIONS``), and every other token is an entity
name. We recover attack steps as (subject, relation, object) triples by scanning for
relation tokens and taking their neighbours.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from atlas.schema import EDGE_TYPES

# relation vocabulary (the middle element of every schema triple)
RELATIONS: frozenset[str] = frozenset(rel for _, rel, _ in EDGE_TYPES)


@dataclass
class GroundTruth:
    scenario: str
    iocs: set[str]                                  # seed malicious labels (lower-cased)
    entities: set[str]                              # malicious entities in the attack subgraph
    steps: list[tuple[str, str, str]]               # unique (subj, rel, obj) attack events
    techniques: set[str] = field(default_factory=set)  # ATT&CK techniques (from the mapper)
    ordered_steps: list[tuple[str, str, str]] = field(default_factory=list)  # curated story_file order (S1/M1 only)

    @property
    def n_steps(self) -> int:
        return len(self.steps)


def ground_truth_from_graph(data, iocs: set[str], scenario: str) -> GroundTruth:
    """Primary, UNIFORM ground truth (available for all 16 units): the
    malicious-incident subgraph of the complete provenance graph. Entities are the
    flagged-malicious nodes; steps are unique (subj, rel, obj) edges touching a
    malicious node; techniques come from the fixed ATT&CK rule mapper. This is the
    same attack-subgraph the mapper scores, so GT and detection are consistent."""
    from atlas.mapper import detect_techniques

    mal_names: dict[str, set[str]] = {}
    for nt in data.node_types:
        y = data[nt].y_malicious
        names = data[nt].node_name
        mal_names[nt] = {str(names[i]).lower() for i in range(len(names)) if float(y[i]) > 0.5}
    entities = set().union(*mal_names.values()) if mal_names else set()

    steps: set[tuple[str, str, str]] = set()
    for et in data.edge_types:
        s, r, d = et
        ei = data[et].edge_index
        sn, dn = data[s].node_name, data[d].node_name
        ms, md = mal_names.get(s, set()), mal_names.get(d, set())
        for j in range(ei.size(1)):
            su, dv = str(sn[int(ei[0, j])]).lower(), str(dn[int(ei[1, j])]).lower()
            if su in ms or dv in md:
                steps.add((su, r, dv))

    techs = {t for t, c in detect_techniques(data, malicious_only=True).items() if c > 0}
    return GroundTruth(scenario=scenario, iocs=iocs, entities=entities,
                       steps=sorted(steps), techniques=techs)


def parse_story_file(path: Path) -> tuple[set[str], list[tuple[str, str, str]]]:
    """Return (entities, ordered attack steps) from an ATLAS story_file."""
    toks = Path(path).read_text(errors="replace").split()
    steps: list[tuple[str, str, str]] = []
    entities: set[str] = set()
    for i, tok in enumerate(toks):
        if tok in RELATIONS and 0 < i < len(toks) - 1:
            subj, obj = toks[i - 1].lower(), toks[i + 1].lower()
            # guard: neighbours must be entities, not other relations
            if subj in RELATIONS or obj in RELATIONS:
                continue
            steps.append((subj, tok, obj))
            entities.add(subj)
            entities.add(obj)
    return entities, steps


def resolve_story_paths(log_path: Path) -> tuple[Path | None, Path | None]:
    """From a preprocessed-log path (<scenario>/output/<log>), find its story_file
    and malicious_labels.txt."""
    name = log_path.name
    out_dir = log_path.parent
    story = out_dir / f"story_file_{name}"
    # malicious_labels lives under the matching testing/training_logs/<base>/
    scenario_root = log_path.parent.parent
    labels = None
    for split, prefix in (("testing_logs", "testing_preprocessed_logs_"),
                          ("training_logs", "training_preprocessed_logs_")):
        if name.startswith(prefix):
            labels = scenario_root / split / name[len(prefix):] / "malicious_labels.txt"
            break
    return (story if story.exists() else None,
            labels if (labels and labels.exists()) else None)


def load_ground_truth(complete_data, log_path: Path, scenario: str) -> GroundTruth:
    """Build the uniform graph-based GT (all 16 units) and, where ATLAS ships a
    curated ``story_file`` (S1/M1), attach its ordered steps as a richer cross-check."""
    story_path, labels_path = resolve_story_paths(Path(log_path))
    iocs: set[str] = set()
    if labels_path:
        iocs = {ln.strip().lower() for ln in labels_path.read_text(errors="replace").splitlines()
                if ln.strip()}
    gt = ground_truth_from_graph(complete_data, iocs, scenario)
    if story_path:
        _, ordered = parse_story_file(story_path)
        gt.ordered_steps = ordered
    return gt
