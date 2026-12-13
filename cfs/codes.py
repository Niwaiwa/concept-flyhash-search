"""概念ベクトル（Ruri v3）と FlyHash 符号。平均と拡張行列は固定。"""
import os
import numpy as np

MODEL, REVISION = "cl-nagoya/ruri-v3-30m", "24899e5de370b56d179604a007c0d727bf144504"
_model = None


def model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL, revision=REVISION, device="cpu")
    return _model


def embed(texts, prefix=""):
    return model().encode([prefix + t for t in texts], batch_size=128, normalize_embeddings=True)


class Codebook:
    def __init__(self, groups, m=8192, s=32, k=32, seed=42, cache="cache"):
        self.groups, self.k = groups, k
        os.makedirs(cache, exist_ok=True)
        words = sorted({w for ws in groups.values() for w in ws})
        f = f"{cache}/headwords.npy"
        if os.path.exists(f):
            E = np.load(f)
        else:
            E = embed(words)
            np.save(f, E)
        self.vec = dict(zip(words, E))
        self.mean = E.mean(0)  # 1回だけ作って固定
        g = np.random.Generator(np.random.PCG64(seed))
        self.W = np.zeros((m, E.shape[1]), np.float32)
        for i in range(m):
            self.W[i, g.choice(E.shape[1], s, replace=False)] = 1
        self.codes, self.model_calls = {}, 0

    def _vector(self, cid):
        if cid.startswith("syn:"):
            return np.mean([self.vec[w] for w in self.groups[int(cid[4:])]], axis=0)
        word = cid[2:]
        if word not in self.vec:
            self.model_calls += 1
            self.vec[word] = embed([word])[0]
        return self.vec[word]

    def code(self, cid):
        if cid not in self.codes:
            x = self._vector(cid) - self.mean
            act = self.W @ (x / np.linalg.norm(x))
            top = np.argsort(-act, kind="stable")[: self.k]  # 同点は位置の小さい方
            self.codes[cid] = frozenset(int(i) for i in top)
        return self.codes[cid]
