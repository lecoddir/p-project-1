"""ONNX Runtime으로 돌리는 소형 문장 임베딩 모델 (PyTorch 없이 CPU에서 동작)."""
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from . import config

BATCH = 16


def _fetch(repo: str, filename: str) -> str:
    """Use provisioned local files only; graph startup must never download a model."""
    local_dir = config.MODELS_DIR / repo.replace("/", "__")
    path = local_dir / filename
    if path.exists():
        return str(path)
    raise FileNotFoundError("Local embedding model is not provisioned: " + filename)


class Embedder:
    def __init__(self):
        started = time.perf_counter()
        repo = config.JUDGE_EMBED_REPO
        tokenizer_path = _fetch(repo, "tokenizer.json")
        model_path = _fetch(repo, config.JUDGE_EMBED_FILE)

        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(max_length=config.JUDGE_MAX_TOKENS)
        self.tokenizer.no_padding()  # 길이가 비슷한 것끼리 묶어서 직접 채운다
        pad_id = self.tokenizer.token_to_id("<pad>")
        self.pad_id = pad_id if pad_id is not None else 0

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if config.JUDGE_THREADS > 0:
            options.intra_op_num_threads = config.JUDGE_THREADS
        try:
            self.session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        except Exception:
            # 경로 문제로 열지 못하는 환경 대비: 파일 내용을 직접 넘긴다
            self.session = ort.InferenceSession(
                Path(model_path).read_bytes(), options, providers=["CPUExecutionProvider"]
            )
        self.input_names = {i.name for i in self.session.get_inputs()}
        outputs = [o.name for o in self.session.get_outputs()]
        if "sentence_embedding" in outputs:
            self.output_name = "sentence_embedding"
        elif "last_hidden_state" in outputs:
            self.output_name = "last_hidden_state"
        else:
            self.output_name = outputs[0]

        self.name = f"{repo}:{config.JUDGE_EMBED_FILE}"
        self._lock = threading.Lock()
        self.embed(["warm up"])  # 첫 호출의 그래프 준비 시간을 미리 써 둔다
        self.load_ms = (time.perf_counter() - started) * 1000

    def embed(self, texts: list[str]) -> np.ndarray:
        """문장들을 L2 정규화된 벡터로 바꾼다. 결과 shape: (len(texts), dim)."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        prefix = config.JUDGE_TEXT_PREFIX
        with self._lock:
            encoded = self.tokenizer.encode_batch([prefix + (t.strip() or "-") for t in texts])
        # 길이순으로 묶으면 짧은 문장이 긴 문장 길이만큼 채워지는 낭비가 줄어든다
        order = sorted(range(len(texts)), key=lambda i: len(encoded[i].ids))
        result: list[np.ndarray | None] = [None] * len(texts)
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            vecs = self._run([encoded[i].ids for i in idx])
            for i, v in zip(idx, vecs):
                result[i] = v
        return np.stack(result)

    def _run(self, batch_ids: list[list[int]]) -> np.ndarray:
        length = max(len(ids) for ids in batch_ids)
        ids = np.full((len(batch_ids), length), self.pad_id, dtype=np.int64)
        mask = np.zeros_like(ids)
        for row, seq in enumerate(batch_ids):
            ids[row, :len(seq)] = seq
            mask[row, :len(seq)] = 1
        feeds = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        out = self.session.run([self.output_name], feeds)[0]
        if out.ndim == 3:
            if config.JUDGE_POOLING == "cls":
                vec = out[:, 0, :]
            else:
                m = mask[..., None].astype(np.float32)
                vec = (out * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
        else:
            vec = out
        vec = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12)
        return vec.astype(np.float32)
