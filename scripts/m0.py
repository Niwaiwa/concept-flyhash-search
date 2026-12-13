"""M0: FlyHash 後のビット重なりが、似た語と無関係な語を分けられるか（語単位の確認のみ。検索の質ではない）。
Go 基準（結果を見たあとに文章化した目安）: 手書き言い換えの AUC(k=32) >= 0.80 かつ 生の cos との差 <= 0.10、
無関係で重なり3以上が5%以下、語の追加で既存コード不変、2回の実行で sha256 一致。"""
import csv, hashlib, json, random, sys
import os
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from m0_pairs import PARAPHRASE, RELATED, DOMAIN, NEW_WORDS

MODEL = "cl-nagoya/ruri-v3-30m"
M, S, SEED, KS = 8192, 32, 42, [8, 16, 32, 64, 128]
PREFIX = ""  # Ruri v3 のモデルカード: 空文字 = 意味の符号化用

# ---- 辞書の読み込み: group -> [(lexeme, form, abbr, var, headword, expand)] ----
groups = {}
for r in csv.reader(open("external/synonyms.txt", encoding="utf-8")):
    if not r or not r[0].strip() or len(r) < 9: continue
    groups.setdefault(r[0], []).append((r[3], r[4], r[5], r[6], r[8], r[2]))
rep = {g: [e for e in es if e[1:4] == ("0", "0", "0") and e[5] != "2" and len(e[4]) >= 2] for g, es in groups.items()}
rng = random.Random(SEED)

def dict_pairs(n):
    out = []
    for g in rng.sample(sorted(rep), len(rep)):
        lex = {}
        for e in rep[g]: lex.setdefault(e[0], e[4])
        if len(lex) >= 2:
            a, b = rng.sample(sorted(lex), 2); out.append((lex[a], lex[b]))
        if len(out) == n: break
    return out
def variant_pairs(n):  # 同じ語彙素内の表記ゆれ（例: 支払い/支払）
    out = []
    for g in rng.sample(sorted(groups), len(groups)):
        by = {}
        for e in groups[g]:
            if e[5] != "2": by.setdefault(e[0], []).append(e[4])
        for ws in by.values():
            if len(set(ws)) >= 2: out.append(tuple(rng.sample(sorted(set(ws)), 2))); break
        if len(out) == n: break
    return out
pool = sorted({e[4] for es in rep.values() for e in es})
def random_pairs(n, left=None):
    out = []
    while len(out) < n:
        a = rng.choice(left) if left else rng.choice(pool); b = rng.choice(pool)
        if a != b and not (set(a) & set(b)): out.append((a, b))
    return out

P = {"辞書の同義語": dict_pairs(100), "辞書の表記ゆれ": variant_pairs(50), "手書きの言い換え": PARAPHRASE,
     "手書きの関連語": RELATED, "無関係（辞書からランダム）": random_pairs(100),
     "無関係（要の語×ランダム）": random_pairs(40, DOMAIN)}
words = sorted({w for ps in P.values() for p in ps for w in p} | set(DOMAIN) | set(NEW_WORDS))

# ---- Ruri v3 で埋め込み ----
from sentence_transformers import SentenceTransformer
model = SentenceTransformer(MODEL, revision="24899e5de370b56d179604a007c0d727bf144504", device="cpu")
def embed(ws, bs=256):
    return model.encode([PREFIX + w for w in ws], batch_size=bs, normalize_embeddings=True)
allw = sorted(set(pool) | set(words))
os.makedirs("cache", exist_ok=True)
try: E_all = np.load("cache/m0_emb_all.npy"); assert len(E_all) == len(allw)
except Exception: E_all = embed(allw); np.save("cache/m0_emb_all.npy", E_all)
idx = {w: i for i, w in enumerate(allw)}
mean0 = E_all.mean(0)  # 平均は最初に1回だけ作って固定する（設計どおり）

def prep(E, mean): X = E - mean; return X / np.linalg.norm(X, axis=1, keepdims=True)
def make_W(m=M, s=S, d=256, seed=SEED):
    g = np.random.Generator(np.random.PCG64(seed)); W = np.zeros((m, d), np.float32)
    for i in range(m): W[i, g.choice(d, s, replace=False)] = 1
    return W
def order(X, W): return np.argsort(-(X @ W.T), axis=1, kind="stable")  # 同点は位置の小さい方
def codes_of(X, W, k): return [frozenset(r[:k].tolist()) for r in order(X, W)]

W = make_W(); Xall = prep(E_all, mean0); ORD = order(Xall[[idx[w] for w in words]], W)
widx = {w: i for i, w in enumerate(words)}
def overlap(a, b, k): return len(set(ORD[widx[a], :k]) & set(ORD[widx[b], :k]))
def cos(a, b, X): return float(X[idx[a]] @ X[idx[b]])
def bigram_jaccard(a, b):
    f = lambda w: {w[i:i+2] for i in range(len(w)-1)} or {w}
    A, B = f(a), f(b); return len(A & B) / len(A | B)

def auc(pos, neg, seed=0):
    y = [1]*len(pos) + [0]*len(neg); sc = list(pos) + list(neg); a = roc_auc_score(y, sc)
    g = np.random.default_rng(seed); p, n = np.array(pos), np.array(neg); bs = []
    for _ in range(500):
        bp, bn = g.choice(p, len(p)), g.choice(n, len(n))
        bs.append(roc_auc_score([1]*len(bp)+[0]*len(bn), np.r_[bp, bn]))
    return round(a, 3), [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]

R = {"counts": {n: len(p) for n, p in P.items()}, "n_words": len(words), "n_pool": len(pool)}
# 手書き言い換えのうち、辞書で同じグループに入っているもの（辞書に有利になっていないかの確認）
from sudachipy import Dictionary, SplitMode
tk = Dictionary(dict="core").tokenizer()
gid = lambda w: {g for m in tk.tokenize(w, SplitMode.C) for g in m.synonym_group_ids()}
R["paraphrase_in_same_dict_group"] = sum(bool(gid(a) & gid(b)) for a, b in PARAPHRASE)
R["paraphrase_word_in_dict"] = sum(bool(gid(a)) and bool(gid(b)) for a, b in PARAPHRASE)

scores = {}
for name, ps in P.items():
    scores[name] = {"cos_raw": [cos(a, b, E_all) for a, b in ps], "cos_centered": [cos(a, b, Xall) for a, b in ps],
                    "bigram": [bigram_jaccard(a, b) for a, b in ps]}
    for k in KS: scores[name][f"ov{k}"] = [overlap(a, b, k) for a, b in ps]
R["groups"] = {n: {"k32_mean": round(float(np.mean(s["ov32"])), 2), "k32_median": float(np.median(s["ov32"])),
                   "k32_share_ge1": round(float(np.mean(np.array(s["ov32"]) >= 1)), 2),
                   "k32_share_ge3": round(float(np.mean(np.array(s["ov32"]) >= 3)), 2),
                   "cos_raw_mean": round(float(np.mean(s["cos_raw"])), 3), "cos_raw_median": round(float(np.median(s["cos_raw"])), 3)}
               for n, s in scores.items()}
R["chance_overlap_k32"] = round(32 * 32 / M, 3)
neg = ["無関係（辞書からランダム）", "無関係（要の語×ランダム）"]
negs = lambda key: sum((scores[n][key] for n in neg), [])
R["auc"] = {}
for pos in ["辞書の同義語", "辞書の表記ゆれ", "手書きの言い換え", "手書きの関連語"]:
    R["auc"][pos] = {key: auc(scores[pos][key], negs(key)) for key in ["cos_raw", "cos_centered", "ov8", "ov16", "ov32", "ov64", "ov128", "bigram"]}
R["auc"]["言い換え vs 関連語"] = {key: auc(scores["手書きの言い換え"][key], scores["手書きの関連語"][key]) for key in ["cos_raw", "ov32", "ov64"]}

R["ksweep"] = {str(k): {"expected_chance_overlap": round(k*k/M, 2),
    **{n: round(float(np.mean(scores[n][f"ov{k}"])), 2) for n in P},
    "無関係で重なり1以上の割合": round(float(np.mean(np.array(negs(f"ov{k}")) >= 1)), 2),
    "言い換えで重なり1以上の割合": round(float(np.mean(np.array(scores["手書きの言い換え"][f"ov{k}"]) >= 1)), 2),
    "AUC言い換え": R["auc"]["手書きの言い換え"][f"ov{k}"][0], "AUC辞書同義語": R["auc"]["辞書の同義語"][f"ov{k}"][0]} for k in KS}
# ---- 追加と決定性 ----
base = [w for w in words if w not in NEW_WORDS]
Eb = embed(base); Xb = prep(Eb, mean0); cb = codes_of(Xb, W, 32)
Xn = prep(embed(NEW_WORDS), mean0); cn = codes_of(Xn, W, 32)
both = codes_of(prep(embed(base + NEW_WORDS), mean0), W, 32)
R["add_word"] = {"base_codes_unchanged_after_adding": both[:len(base)] == cb, "new_codes_match_batch_vs_alone": both[len(base):] == cn,
                 "new_words_nonempty": all(len(c) == 32 for c in cn)}
# 悪い例: 追加のたびに平均を作り直す
mean1 = np.vstack([E_all, embed(NEW_WORDS)]).mean(0)
c1 = codes_of(prep(Eb, mean1), W, 32)
R["recompute_mean_pitfall"] = {"words_with_changed_code": sum(a != b for a, b in zip(cb, c1)), "of": len(cb),
                              "mean_bits_changed": round(float(np.mean([len(a - b) for a, b in zip(cb, c1)])), 2)}
# バッチの組み方で埋め込みがぶれるか（パディングの影響）
E1 = np.vstack([embed([w], 1) for w in base[:200]]); Ea = embed(base[:200], 64)
c_1 = codes_of(prep(E1, mean0), W, 32); c_a = codes_of(prep(Ea, mean0), W, 32)
R["batch_size_effect"] = {"max_abs_emb_diff": float(np.abs(E1 - Ea).max()), "codes_differ": sum(a != b for a, b in zip(c_1, c_a)), "of": len(c_1)}
h = hashlib.sha256(b"".join(np.array(sorted(c), np.int32).tobytes() for c in cb)).hexdigest()
R["codes_sha256"] = h
R["env"] = {"model": MODEL, "prefix": repr(PREFIX), "m": M, "s": S, "seed": SEED}
json.dump({"R": R, "pairs": P}, open("results/m0_results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
