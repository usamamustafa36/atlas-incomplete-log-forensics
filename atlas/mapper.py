"""Stage 4 -- map provenance motifs to MITRE ATT&CK Enterprise techniques, and
measure whether edge reconstruction restores forensic signal lost to telemetry gaps.

DESIGN (and its honest limits). We use a small, TRANSPARENT rule set that fires an
ATT&CK Enterprise technique when a recognizable provenance motif is present in the
graph (e.g. a process executing an interpreter image -> T1059). The rules are FIXED
(not learned), so the whole stage is leave-one-scenario-out safe -- unlike a learned
per-technique matcher, which the prior thesis found degenerate under LOFO (a held-out
scenario's signature technique has no positives, so the learner always predicts
"absent").

GROUND TRUTH is operational, not analyst-labelled: a technique is "true" for a unit
iff the SAME rules fire on its COMPLETE (pre-loss) graph. We then ask: how many of
those techniques drop out under telemetry loss, and how many does reconstruction
restore? This measures recovery of *rule-detectable* signal, NOT agreement with a
human analyst's ATT&CK labelling -- stated as a limitation. Reference [12] = the
ATT&CK Enterprise matrix.

Confidence in a fired technique is TEMPERATURE-CALIBRATED: p = sigmoid((count-1)/T),
with T fit on the training folds to minimise NLL; we report Expected Calibration
Error before/after.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from torch_geometric.data import HeteroData

EdgeType = tuple[str, str, str]

# ---- ATT&CK Enterprise techniques we can ground in the ATLAS schema ----------
TECHNIQUES: dict[str, str] = {
    "T1059": "Command and Scripting Interpreter",
    "T1071": "Application Layer Protocol",
    "T1071.004": "Application Layer Protocol: DNS",
    "T1105": "Ingress Tool Transfer",
    "T1204": "User Execution",
    "T1547": "Boot or Logon Autostart Execution",
}

_INTERPRETERS = ("powershell", "cmd.exe", "wscript", "cscript", "mshta", "rundll32",
                 "regsvr32", "wmic", "python", "\\bash", "/bash", "perl", "msbuild")
_AUTOSTART = ("currentversion\\run", "\\startup\\", "start menu\\programs\\startup",
              "/etc/rc", "/etc/init", "launchagents", "currentversion\\runonce")


def _mal_arrays(data: HeteroData) -> dict[str, "torch.Tensor"]:
    return {nt: (data[nt].y_malicious > 0.5) for nt in data.node_types}


def _iter_edges(data: HeteroData, et: EdgeType, mal=None, malicious_only: bool = False):
    """Yield (src_name, dst_name) for edges of ``et``; if malicious_only, keep only
    edges with at least one endpoint flagged malicious (the attack subgraph)."""
    if et not in set(data.edge_types):
        return
    s, _, d = et
    ei = data[et].edge_index
    sn, dn = data[s].node_name, data[d].node_name
    for j in range(ei.size(1)):
        si, di = int(ei[0, j]), int(ei[1, j])
        if malicious_only and mal is not None and not (bool(mal[s][si]) or bool(mal[d][di])):
            continue
        yield str(sn[si]).lower(), str(dn[di]).lower()


def _count(data: HeteroData, et: EdgeType, mal=None, malicious_only: bool = False) -> int:
    return sum(1 for _ in _iter_edges(data, et, mal, malicious_only))


def detect_techniques(data: HeteroData, malicious_only: bool = True) -> dict[str, int]:
    """Return {technique_id: evidence_count} for the fixed rule set.

    Default ``malicious_only=True`` restricts evidence to the ATTACK subgraph (edges
    incident to an ATLAS-flagged malicious node). This is both the forensically
    meaningful signal (the attacker's techniques) AND the only non-degenerate one:
    background techniques like T1071 have thousands of edges and never drop out under
    modest loss, so whole-graph technique recall is a trivial 1.00. Set False for the
    whole-graph view (reported as context)."""
    mal = _mal_arrays(data) if malicious_only else None
    out: dict[str, int] = {t: 0 for t in TECHNIQUES}

    # T1059: process executes an interpreter/script image
    for et in (("Process", "executed", "File"), ("Process", "execute", "File")):
        for sname, dname in _iter_edges(data, et, mal, malicious_only):
            if any(p in sname or p in dname for p in _INTERPRETERS):
                out["T1059"] += 1

    # T1071: application-layer network communication (host<->host)
    net = (_count(data, ("Connection", "connect", "Process"), mal, malicious_only)
           + _count(data, ("IP", "connected_remote_ip", "Process"), mal, malicious_only)
           + _count(data, ("IP", "connected_remote_ip", "Connection"), mal, malicious_only)
           + _count(data, ("Session", "sock_send", "Session"), mal, malicious_only))
    out["T1071"] = net

    # T1071.004: DNS resolution activity
    out["T1071.004"] = _count(data, ("Domain", "resolve", "IP"), mal, malicious_only)

    # T1105: ingress tool transfer -- web activity co-occurring with file writes
    web = _count(data, ("WebObject", "web_request", "Domain"), mal, malicious_only)
    writes = _count(data, ("File", "write", "Process"), mal, malicious_only)
    out["T1105"] = writes if web > 0 else 0

    # T1204: user execution -- executions occurring alongside web-delivered content
    execs = _count(data, ("Process", "executed", "File"), mal, malicious_only)
    out["T1204"] = execs if web > 0 else 0

    # T1547: autostart persistence -- writes to known autostart locations
    for sname, dname in _iter_edges(data, ("File", "write", "Process"), mal, malicious_only):
        if any(a in sname for a in _AUTOSTART):
            out["T1547"] += 1

    return out


def present_set(data: HeteroData, malicious_only: bool = True) -> set[str]:
    return {t for t, c in detect_techniques(data, malicious_only).items() if c > 0}


# ---- temperature calibration -------------------------------------------------

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def confidence(count: int, temp: float) -> float:
    return _sigmoid((count - 1.0) / max(temp, 1e-3))


def calibrate_temperature(rows: list[tuple[int, int]], grid: np.ndarray | None = None) -> float:
    """rows = [(evidence_count, present_in_complete)]. Return T minimising NLL."""
    if not rows:
        return 1.0
    if grid is None:
        grid = np.concatenate([np.linspace(0.2, 5, 25), np.linspace(5, 40, 15)])
    counts = np.array([c for c, _ in rows], dtype=float)
    labels = np.array([y for _, y in rows], dtype=float)
    best_T, best_nll = 1.0, float("inf")
    for T in grid:
        p = 1.0 / (1.0 + np.exp(-(counts - 1.0) / max(T, 1e-3)))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        nll = -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))
        if nll < best_nll:
            best_nll, best_T = nll, float(T)
    return best_T


def ece(probs: list[float], labels: list[int], n_bins: int = 10) -> float:
    if not probs:
        return 0.0
    probs = np.asarray(probs); labels = np.asarray(labels, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (probs >= bins[i]) & (probs < bins[i + 1] if i < n_bins - 1 else probs <= bins[i + 1])
        if m.sum() == 0:
            continue
        e += (m.sum() / len(probs)) * abs(probs[m].mean() - labels[m].mean())
    return float(e)


# ---- uplift on one unit ------------------------------------------------------

@dataclass
class AttackResult:
    truth: set            # techniques present in COMPLETE graph (ground truth)
    lossy: set            # detected in lossy graph
    recon: set            # detected in reconstructed graph
    recall_lossy: float
    recall_recon: float
    precision_recon: float
    n_truth: int


def attack_uplift(complete: HeteroData, lossy: HeteroData, recon: HeteroData) -> AttackResult:
    truth = present_set(complete)
    lo = present_set(lossy)
    re = present_set(recon)
    n = len(truth) or 1
    recall_lossy = len(lo & truth) / n
    recall_recon = len(re & truth) / n
    precision_recon = (len(re & truth) / len(re)) if re else 0.0
    return AttackResult(truth=truth, lossy=lo, recon=re,
                        recall_lossy=recall_lossy, recall_recon=recall_recon,
                        precision_recon=precision_recon, n_truth=len(truth))
