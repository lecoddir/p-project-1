"""Deterministic query/passage retrieval; the model never decides a parent here."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import base64
import json
import math
import re
import unicodedata

import numpy as np


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    return sha256(raw).hexdigest()


def terms(text):
    normalized = unicodedata.normalize("NFKC", text)
    tokens = re.findall(r"[가-힣]+|[a-zA-Z_][a-zA-Z_0-9]*|\d+(?:[.]\d+)*", normalized)
    folded = [t.casefold() for t in tokens if t.casefold() != t]
    return tokens + folded + [word[i:i+2] for word in tokens if re.fullmatch("[가-힣]+", word)
                     for i in range(len(word)-1)]


class BM25:
    def __init__(self, texts):
        self.docs = [Counter(terms(t)) for t in texts]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.mean = sum(self.lengths) / max(1, len(self.docs)) or 1
        freq = Counter(term for doc in self.docs for term in doc)
        self.idf = {t: math.log1p((len(self.docs)-v+.5)/(v+.5)) for t, v in freq.items()}

    def scores(self, text):
        query = set(terms(text))
        result = []
        for doc, length in zip(self.docs, self.lengths):
            norm = 1.2 * (.25 + .75 * length / self.mean)
            result.append(sum(self.idf[t] * doc[t] * 2.2 / (doc[t]+norm)
                              for t in sorted(query.intersection(doc))))
        return result


@dataclass(frozen=True)
class Chunk:
    tid: str
    field: str
    start: int
    end: int
    text: str
    ids: tuple


class LocalE5:
    def __init__(self, dense=True):
        from tokenizers import Tokenizer
        from app import config
        from app.embedder import Embedder
        base = config.MODELS_DIR / "intfloat__multilingual-e5-small"
        tokenizer = base / "tokenizer.json"
        model = base / "onnx/model_qint8_avx512_vnni.onnx"
        tokenizer_hash = sha256(tokenizer.read_bytes()).hexdigest()
        model_hash = sha256(model.read_bytes()).hexdigest() if dense else None
        if tokenizer_hash != "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39":
            raise ValueError("unexpected_e5_tokenizer")
        if dense and model_hash != "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88":
            raise ValueError("unexpected_e5_model")
        if dense and (config.JUDGE_POOLING != "mean" or config.JUDGE_EMBED_REPO != "intfloat/multilingual-e5-small"
                      or config.JUDGE_EMBED_FILE != "onnx/model_qint8_avx512_vnni.onnx"):
            raise ValueError("proposed_e5_configuration_mismatch")
        self.encoder = Embedder() if dense else None
        self.tok = Tokenizer.from_file(str(tokenizer))
        self.tok.no_truncation()
        self.tok.no_padding()
        self.identity = {"model_sha256": model_hash, "tokenizer_sha256": tokenizer_hash,
                         "dimension": 384 if dense else None, "preprocessing": "e5-128.body100.stride80.bm25-v1"}
        self.markers = {p: self.tok.encode(p+":", add_special_tokens=False).ids for p in ("query", "passage")}
        self.start = self.tok.token_to_id("<s>")
        self.end = self.tok.token_to_id("</s>")

    def chunks(self, turn, role, multi=True):
        fields = (("user", turn.question), ("assistant", turn.answer)) if multi else (("qa", turn.question+"\n"+turn.answer),)
        rows = []
        prefix = self.markers[role]
        for field, text in fields:
            body = self.tok.encode(text, add_special_tokens=False)
            size = 100 if multi else 128-len(prefix)-2
            for offset in range(0, max(1, len(body.ids)), 80 if multi else max(1, len(body.ids))):
                stop = min(len(body.ids), offset+size)
                a = body.offsets[offset][0] if body.ids else 0
                b = body.offsets[stop-1][1] if body.ids else 0
                ids = (self.start, *prefix, *body.ids[offset:stop], self.end)
                if len(ids) > 128:
                    raise ValueError("e5_input_overflow")
                rows.append(Chunk(turn.turn_id, field, a, b, text[a:b], ids))
                if stop == len(body.ids) or not multi:
                    break
        return rows

    def vectors(self, rows):
        batches = [self.encoder._run([r.ids for r in rows[i:i+16]]) for i in range(0, len(rows), 16)]
        result = np.concatenate(batches)
        if result.shape != (len(rows), 384) or not np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-4):
            raise ValueError("invalid_e5_vectors")
        return result


def candidate_count(n):
    return min(n, max(12, math.ceil(.45*n)))


def explicit_and_quoted(request):
    text = request.question+"\n"+request.answer
    prior = [t.turn_id for t in request.prefix]
    # Match complete identifier tokens. Long natural-language quotes must match raw prior text.
    explicit = {tid for tid in prior if re.search(r"(?<![\w-])"+re.escape(tid)+r"(?![A-Za-z0-9_-])", text)}
    for num in re.findall(r"(?:제\s*)?(\d+)\s*번\s*(?:문답|질문|답변)", text):
        if request.metadata_mode == "service":
            named = f"T{int(num):02d}"
            if named in prior: explicit.add(named)
        elif 1 <= int(num) <= len(prior):
            explicit.add(prior[int(num)-1])
    quotes = []
    for opening, closing in (('"','"'), ("'","'"), ("“","”"), ("「","」"), ("‘","’"), ("«","»")):
        pattern = re.escape(opening) + r"([^\n" + re.escape(closing) + r"]{4,})" + re.escape(closing)
        quotes.extend(q for q in re.findall(pattern, text) if len(q.strip()) >= 4)
    quoted = {t.turn_id for t in request.prefix if any(q in t.question or q in t.answer for q in quotes)}
    selection = request.quote or {}
    if selection.get("text") and any(t.turn_id==selection.get("turn_id") and selection["text"] in t.answer for t in request.prefix):
        quoted.add(selection["turn_id"])
    return explicit, quoted


def rank_ids(rows, scores, order):
    by_turn = {}
    for row, score in zip(rows, scores):
        by_turn[row.tid] = max(by_turn.get(row.tid, -math.inf), float(score))
    return sorted(by_turn, key=lambda tid: (-by_turn[tid], order[tid])), by_turn


def fuse(rankings, order):
    scores = Counter()
    for ranked in rankings:
        for rank, tid in enumerate(dict.fromkeys(ranked), 1):
            scores[tid] += 1 / (60 + rank)
    return sorted(scores, key=lambda tid: (-scores[tid], order[tid])), dict(scores)


class Search:
    def __init__(self, backend, without):
        self.backend = backend
        self.without = without
        self.cache = {}

    def index(self, turns):
        docs = []
        all_vectors = []
        for t in turns:
            key = (t.session_id, t.turn_id, digest([t.question, t.answer]))
            if key not in self.cache:
                chunks = self.backend.chunks(t, "passage", self.without != "multi_granular")
                self.cache[key] = chunks, self.backend.vectors(chunks) if self.without != "dense" else None
            rows, vectors = self.cache[key]
            docs.extend(rows)
            if vectors is not None:
                all_vectors.append(vectors)
        return docs, all_vectors

    def snapshot(self, turns):
        docs, _ = self.index(turns)
        mapping = [[r.tid, r.field, r.start, r.end, digest(r.ids)] for r in docs]
        return {**self.backend.identity, "multi_granular": self.without != "multi_granular",
                "chunks": len(mapping), "mapping_sha256": digest(mapping)}

    def export_passage(self, turn, engine_id):
        key = (turn.session_id,turn.turn_id,digest([turn.question,turn.answer]))
        rows, vectors = self.cache[key]
        block = {"identity":self.backend.identity,"engine":engine_id,"input":list(key),
                 "mapping":digest([[r.field,r.start,r.end,r.ids] for r in rows]),
                 "vectors":base64.b64encode(np.asarray(vectors,dtype="<f4").tobytes()).decode("ascii")}
        return {**block,"sha256":digest(block)}

    def restore_passage(self, turn, engine_id, block):
        key = (turn.session_id,turn.turn_id,digest([turn.question,turn.answer]))
        if (not isinstance(block,dict) or block.get("input") != list(key) or block.get("engine") != engine_id
                or block.get("identity") != self.backend.identity
                or block.get("sha256") != digest({k:v for k,v in block.items() if k!="sha256"})):
            return False
        rows = self.backend.chunks(turn,"passage",self.without != "multi_granular")
        if block["mapping"] != digest([[r.field,r.start,r.end,r.ids] for r in rows]):
            return False
        try:
            matrix = np.frombuffer(base64.b64decode(block["vectors"],validate=True),dtype="<f4")
            matrix = matrix.reshape((len(rows), self.backend.identity["dimension"]))
        except (ValueError, TypeError, KeyError):
            return False
        if not np.allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-4):
            return False
        self.cache[key] = rows,matrix
        return True

    def rank(self, request):
        if not request.prefix:
            return [], {}
        rows, vectors = self.index(request.prefix)
        query = self.backend.chunks(request, "query", self.without != "multi_granular")
        order = {t.turn_id: i for i, t in enumerate(request.prefix)}
        dense = self.backend.vectors(query) @ np.concatenate(vectors).T if vectors else None
        sparse = BM25([r.text for r in rows]) if self.without != "sparse" else None
        rankings, raw = {}, {}
        for field in dict.fromkeys(q.field for q in query):
            positions = [i for i, q in enumerate(query) if q.field == field]
            if dense is not None:
                ranks, scores = rank_ids(rows, dense[positions].max(axis=0), order)
                rankings["dense_"+field], raw["dense_"+field] = ranks, scores
            if sparse is not None:
                values = np.max([sparse.scores(query[i].text) for i in positions], axis=0)
                ranks, scores = rank_ids(rows, values, order)
                rankings["sparse_"+field], raw["sparse_"+field] = ranks, scores
        if self.without in ("dense", "sparse"):
            combined = {tid: max(scores[tid] for scores in raw.values()) for tid in order}
            ranked = sorted(order, key=lambda tid: (-combined[tid], order[tid]))
        else:
            ranked, combined = fuse(rankings.values(), order)
        return ranked, {"rankings": rankings, "combined_scores": combined,
                        "fusion": "max_remaining_retriever" if self.without in ("dense","sparse") else "rrf60"}
