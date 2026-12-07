"""E5-small (BERT) embedding in pure numpy. Mean pooling + L2 norm, 'query: ' prefix, max 128 tokens."""
import math, numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

DIR = './e5_model'
H, NH, EPS = 384, 12, 1e-12

class E5:
    def __init__(self, d=DIR):
        f = safe_open(f'{d}/model_fp16.safetensors', 'np')
        self.w = {k: f.get_tensor(k).astype(np.float32) for k in f.keys() if k != 'embeddings.position_ids'}
        self.tok = Tokenizer.from_file(f'{d}/tokenizer.json')
        self.tok.enable_truncation(max_length=128)

    def _ln(self, x, p):
        m = x.mean(-1, keepdims=True); v = x.var(-1, keepdims=True)
        return (x - m) / np.sqrt(v + EPS) * self.w[p + '.weight'] + self.w[p + '.bias']

    @staticmethod
    def _gelu(x):
        return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))

    def _forward(self, ids, mask):
        w = self.w; B, L = ids.shape
        x = w['embeddings.word_embeddings.weight'][ids] + w['embeddings.position_embeddings.weight'][:L][None] \
            + w['embeddings.token_type_embeddings.weight'][0][None, None]
        x = self._ln(x, 'embeddings.LayerNorm')
        bias = (1.0 - mask)[:, None, None, :] * -1e9
        for i in range(12):
            p = f'encoder.layer.{i}.'
            def lin(t, n): return t @ w[p + n + '.weight'].T + w[p + n + '.bias']
            q = lin(x, 'attention.self.query').reshape(B, L, NH, -1).transpose(0, 2, 1, 3)
            k = lin(x, 'attention.self.key').reshape(B, L, NH, -1).transpose(0, 2, 1, 3)
            v = lin(x, 'attention.self.value').reshape(B, L, NH, -1).transpose(0, 2, 1, 3)
            s = q @ k.transpose(0, 1, 3, 2) / math.sqrt(H // NH) + bias
            s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
            c = (s @ v).transpose(0, 2, 1, 3).reshape(B, L, H)
            x = self._ln(lin(c, 'attention.output.dense') + x, p + 'attention.output.LayerNorm')
            h = self._gelu(lin(x, 'intermediate.dense'))
            x = self._ln(lin(h, 'output.dense') + x, p + 'output.LayerNorm')
        m = mask[:, :, None]
        e = (x * m).sum(1) / np.maximum(m.sum(1), 1e-9)
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    def encode(self, texts, bs=16):
        out = []
        for s in range(0, len(texts), bs):
            encs = [self.tok.encode('query: ' + t) for t in texts[s:s + bs]]
            L = max(len(e.ids) for e in encs)
            ids = np.full((len(encs), L), 1, dtype=np.int64); mask = np.zeros((len(encs), L), dtype=np.float32)
            for r, e in enumerate(encs):
                ids[r, :len(e.ids)] = e.ids; mask[r, :len(e.ids)] = 1
            out.append(self._forward(ids, mask))
        return np.concatenate(out) if out else np.zeros((0, H), np.float32)
