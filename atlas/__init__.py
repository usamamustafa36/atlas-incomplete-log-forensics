"""ATLAS ingestion package (post-pivot Stage 1).

Turns ATLAS (Alsaheel et al., USENIX Sec '21) attack-scenario logs into typed
PyG provenance graphs used as the *complete* ground truth for forensic edge
completion. Replaces the old synthetic Tetragon path in ``graph/``.

See ``atlas.ingest`` for the entry point and ``atlas.schema`` for the typed schema.
"""
