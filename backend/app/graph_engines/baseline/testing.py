"""Explicit offline test doubles. These are never evidence of ONNX/API success."""
import hashlib

import numpy as np


class StubEmbedder:
    name = "synthetic_2a:deterministic_stub_not_onnx"
    load_ms = 0.0

    def embed(self, texts):
        vectors = []
        for text in texts:
            raw = hashlib.sha256(text.encode("utf-8")).digest()
            vector = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 127.5
            vectors.append(vector / (np.linalg.norm(vector) + 1e-12))
        return np.stack(vectors) if vectors else np.zeros((0, 32), dtype=np.float32)


async def fake_metadata(messages, current_answer):
    return {"title": "합성 오프라인", "summary": "명시적 fake 메타데이터를 사용한 기능 검사입니다.",
            "link": {"parent": 0, "relation": "new_topic", "refs": []},
            "usage": {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0,
                      "reasoning_tokens": 0, "attempts": [], "purpose": "replay_metadata", "mode": "explicit_fake"},
            "timing": {"elapsed_seconds": 0.0}}
