"""Evidence-based engines; factories do not authorize a provider or network."""
from functools import partial

ENGINE_IDS = ("ecp_v1", "mhrp_v1", "gasp_v1")
SWITCHES = {
    "ecp_v1": ("clarification", "contrastive", "g03"),
    "mhrp_v1": ("dense", "sparse", "multi_granular"),
    "gasp_v1": ("source_ledger", "graph_expansion", "adaptive_verification"),
}


def build(engine_id, *, offline=False, without=None, transport=None, retrieval=None):
    from .engine import EvidenceEngine
    if without is not None and without not in SWITCHES[engine_id]:
        raise ValueError("invalid_single_ablation")
    return EvidenceEngine(engine_id, without, transport, retrieval)


FACTORIES = {name: partial(build, name) for name in ENGINE_IDS}
