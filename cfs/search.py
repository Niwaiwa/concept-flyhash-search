"""BM25（通常 / 疑似語）、密ベクトル、RRF、説明。"""
import numpy as np
from rank_bm25 import BM25Okapi
from . import concepts as C
from .codes import embed


class BM25:
    def __init__(self, docs_tokens):
        self.bm = BM25Okapi([t or ["<empty>"] for t in docs_tokens], k1=1.2, b=0.75)
        self.postings = sum(len(set(t)) for t in docs_tokens)

    def rank(self, q_tokens):
        s = self.bm.get_scores(q_tokens)
        return [i for i in sorted(range(len(s)), key=lambda i: (-s[i], i)) if s[i] > 0]


def bits(text, book, use_synonyms=True, hashed=True):
    """内容語 -> 疑似語。hashed=False なら概念IDそのもの（FlyHash なし）。"""
    out = []
    for _, ids in C.units(text, use_synonyms):
        for cid in ids:
            out += [f"b{b}" for b in sorted(book.code(cid))] if hashed else [cid]
    return out


class Dense:
    def __init__(self, texts):
        self.E = embed(texts, "検索文書: ")

    def rank(self, q):
        s = self.E @ embed([q], "検索クエリ: ")[0]
        return list(np.argsort(-s, kind="stable"))


def rrf(*rankings, c=60):
    score = {}
    for r in rankings:
        for pos, i in enumerate(r):
            score[i] = score.get(i, 0) + 1 / (c + pos + 1)
    return sorted(score, key=lambda i: (-score[i], i))


def explain(query, doc, book, top=4):
    """質問の概念と文書の概念のうち、ビットが重なった組を多い順に。"""
    q, d = C.units(query), C.units(doc)
    pairs = {}
    for qs, qids in q:
        for ds, dids in d:
            for a in qids:
                for b in dids:
                    n = len(book.code(a) & book.code(b))
                    if n >= 3:
                        pairs[(qs, ds)] = max(pairs.get((qs, ds), 0), n)
    return sorted(pairs.items(), key=lambda x: -x[1])[:top]
