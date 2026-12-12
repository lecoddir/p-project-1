"""Explicit selection; importing the registry never loads models or calls APIs."""
from __future__ import annotations

AUTO = object()
BASELINE = "baseline_openai_replay"


def _baseline(*, offline=False, local_judge=AUTO,
              metadata_provider=None, mode="model", load_error=None):
    from .baseline.engine import BaselineEngine
    if local_judge is AUTO:
        from ..judge import Judge
        try:
            if offline:
                from .baseline.testing import StubEmbedder
                local_judge = Judge(embedder=StubEmbedder())
            else:
                local_judge = Judge()
        except Exception as exc:
            local_judge, load_error = None, type(exc).__name__
    if offline and metadata_provider is None:
        from .baseline.testing import fake_metadata
        metadata_provider = fake_metadata
    return BaselineEngine(local_judge=local_judge, metadata_provider=metadata_provider,
                          offline=offline, mode=mode, load_error=load_error)


from .proposed import FACTORIES

_factories = {BASELINE: _baseline, **FACTORIES}


def register_engine(engine_id, factory):
    """Register a trusted application factory at startup, before handling requests."""
    if not isinstance(engine_id, str) or not engine_id or engine_id in _factories or not callable(factory):
        raise ValueError("invalid or duplicate graph engine registration")
    _factories[engine_id] = factory


def create_engine(engine_id=BASELINE, **options):
    if engine_id not in _factories:
        raise ValueError("unknown graph engine")
    return _factories[engine_id](**options)
