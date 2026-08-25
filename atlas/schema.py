"""ATLAS provenance-graph schema.

The ATLAS dataset is ingested as the *complete* ground-truth provenance graph for
this thesis. ATLAS's ``graph_generator.construct_G`` emits a typed networkx
MultiDiGraph; we keep its native node/edge typing as the heterogeneous schema
(faithful to the released data) instead of re-bucketing it. This module is the
single source of truth every downstream consumer (loss models, model, mapper,
release) reads from -- any change here is a versioned breaking change.

(This replaces the Kubernetes/Tetragon schema in ``graph/schema.py``, which is
kept only for the legacy synthetic pipeline.)
"""
from __future__ import annotations

# ---- node types --------------------------------------------------------
NODE_TYPES: tuple[str, ...] = (
    "Process",     # an OS process, keyed "<program>_<pid>"
    "File",        # a file or program-image path
    "IP",          # an IP address
    "Domain",      # a DNS domain name
    "WebObject",   # a URL / web object
    "Connection",  # a host<->host connection (paired 5-tuple)
    "Session",     # a socket session endpoint (ip:port)
)

# raw ATLAS node 'type=' value (lower-cased) -> canonical node type above
ATLAS_NODE_TYPE_MAP: dict[str, str] = {
    "process": "Process",
    "file": "File",
    "ip_address": "IP",
    "domain_name": "Domain",
    "web_object": "WebObject",
    "connection": "Connection",
    "session": "Session",
}

# ---- edge (relation) types --------------------------------------------
# Each entry is (src_type, relation, dst_type). The ingester DERIVES the actual
# triples present in each graph dynamically (it reads each edge's endpoints and
# ``type``); this tuple is the reference contract the ingester validates against
# and that downstream code can rely on. Directions follow ATLAS's construct_G,
# e.g. ``fork`` points child -> parent, file writes point File -> Process.
EDGE_TYPES: tuple[tuple[str, str, str], ...] = (
    ("Process",   "fork",                "Process"),   # child -> parent
    ("Process",   "executed",            "File"),
    ("Process",   "read",                "File"),
    ("Process",   "execute",             "File"),
    ("File",      "write",               "Process"),
    ("File",      "delete",              "Process"),
    ("Domain",    "resolve",             "IP"),
    ("WebObject", "web_request",         "Domain"),
    ("WebObject", "refer",               "WebObject"),
    ("WebObject", "refer",               "Domain"),     # referer given as a bare domain
    ("Connection", "connect",            "Process"),
    ("IP",        "connected_remote_ip", "Process"),
    ("IP",        "connected_remote_ip", "Connection"),
    ("IP",        "connected_session",   "Session"),
    ("Session",   "sock_send",           "Session"),
    ("Session",   "bind",                "Process"),
)

# ---- node features -----------------------------------------------------
# A single uniform feature width across node types keeps the scaffold simple
# (the model uses a per-type input projection). Features are deterministic
# (blake2b hash buckets), so a released graph is reproducible from the log alone.
FEATURE_DIM: int = 32
