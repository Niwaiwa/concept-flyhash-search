"""M2–M3: grounded-graphrag と ja-en-hybrid-search の日本語質問で方式を比べる。設定は data/PLAN.md で事前固定。"""
import glob, json, math, re, statistics, sys, time
sys.path.insert(0, ".")
from cfs import concepts as C
from cfs.codes import Codebook
from cfs.search import BM25, Dense, bits, rrf, explain

G = "external/grounded-graphrag/data"
SEARCH_GOLD = {"q21": "TRV-001", "q22": "TRV-001", "q23": "EXP-001", "q24": "WEL-001", "q25": "WF-001"}


def load_graphrag():
    docs = []
    for f in sorted(glob.glob(f"{G}/docs/*.md")):
        head, body = open(f, encoding="utf-8").read().split("---", 2)[1:]
        title = re.search(r"題名: (.+)", head).group(1)
        docs.append((re.search(r"文書ID: (\S+)", head).group(1), f"{title}\n{body.strip()}"))
    qs = []
    for q in json.load(open(f"{G}/questions.json", encoding="utf-8")):
        gold = SEARCH_GOLD.get(q["id"]) or (q["gold"][0].split()[0] if q["gold"] else None)
        if gold:
            qs.append((q["id"], q["question"], {gold}))
    return docs, qs


def load_hybrid():
    d = "external/ja-en-hybrid-search/data/sample"
    docs = [(j["doc_id"], f'{j["title"]}\n{j["text"]}') for j in map(json.loads, open(f"{d}/docs.jsonl"))]
    rel = {}
    for line in open(f"{d}/qrels.tsv"):
        qid, _, did, _ = line.split()
        rel.setdefault(qid, set()).add(did)
    qs = [(j["query_id"], j["text"], rel[j["query_id"]]) for j in map(json.loads, open(f"{d}/queries.jsonl")) if j["lang"] == "ja"]
    return docs, qs


def metrics(ranked_ids, gold):
    ids = list(dict.fromkeys(ranked_ids))  # 版をまとめ、最初の順位だけ残す
    ranks = [ids.index(g) + 1 for g in gold if g in ids]
    best = min(ranks) if ranks else None
    dcg = sum(1 / math.log2(r + 1) for r in ranks if r <= 10)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 10)))
    return {"R@1": float(bool(best and best <= 1)), "R@3": float(bool(best and best <= 3)),
            "MRR": 1 / best if best else 0.0, "nDCG@10": dcg / idcg, "rank": best}


def build(docs, book, extra_books):
    texts = [t for _, t in docs]
    plain = BM25([C.plain_tokens(t) for t in texts])
    idx = {"plain": plain, "bits": BM25([bits(t, book) for t in texts]),
           "bits_nosyn": BM25([bits(t, book, use_synonyms=False) for t in texts]),
           "ids": BM25([bits(t, book, hashed=False) for t in texts])}
    for k, b in extra_books.items():
        idx[f"bits_k{k}"] = BM25([bits(t, b) for t in texts])
    return idx, Dense(texts)


def methods(idx, dense, book, extra_books, groups):
    B1 = lambda q: idx["plain"].rank(C.plain_tokens(q))
    P1 = lambda q: idx["bits"].rank(bits(q, book))
    m = {"B1 BM25": B1, "B2 BM25+同義語展開": lambda q: idx["plain"].rank(C.expand_query(q, groups)),
         "B3 Ruri密ベクトル": dense.rank, "P1 提案のみ": P1, "P2 提案+BM25(RRF)": lambda q: rrf(B1(q), P1(q)),
         "参考 BM25+Ruri(RRF)": lambda q: rrf(B1(q), dense.rank(q)),
         "切り分け 同義語なし+BM25": lambda q: rrf(B1(q), idx["bits_nosyn"].rank(bits(q, book, use_synonyms=False))),
         "切り分け FlyHashなし+BM25": lambda q: rrf(B1(q), idx["ids"].rank(bits(q, book, hashed=False)))}
    for k, b in extra_books.items():
        m[f"切り分け k={k}+BM25"] = (lambda bb, kk: lambda q: rrf(B1(q), idx[f"bits_k{kk}"].rank(bits(q, bb))))(b, k)
    return m


def main():
    groups = C.load_groups()
    book = Codebook(groups)
    extra = {16: Codebook(groups, k=16), 64: Codebook(groups, k=64)}
    para = json.load(open("data/paraphrases.json", encoding="utf-8"))
    out = {"n": {}, "results": {}, "latency_ms": {}, "index": {}, "cases": {}, "query_model_calls": {}}
    for name, loader, pkey in [("graphrag", load_graphrag, "graphrag"), ("hybrid", load_hybrid, "hybrid")]:
        docs, qs = loader()
        idx, dense = build(docs, book, extra)
        ms = methods(idx, dense, book, extra, groups)
        out["index"][name] = {"docs": len(docs), "postings_plain": idx["plain"].postings,
                              "postings_bits_k32": idx["bits"].postings, "dense_bytes": dense.E.nbytes}
        sets = {"原文": qs, "言い換え": [(i, para[pkey][i], g) for i, _, g in qs]}
        for sname, qset in sets.items():
            key = f"{name}/{sname}"
            out["n"][key] = len(qset)
            before = book.model_calls
            res, lat = {}, {}
            for mname, fn in ms.items():
                rows = []
                for qid, q, gold in qset:
                    r = metrics([docs[i][0] for i in fn(q)], gold)
                    rows.append({"qid": qid, **r})
                res[mname] = {"mean": {k: round(statistics.mean(r[k] for r in rows), 3) for k in ["R@1", "R@3", "MRR", "nDCG@10"]},
                              "per_q": rows}
                times = []
                for _, q, _ in qset:
                    t = time.perf_counter()
                    for _ in range(20):
                        fn(q)
                    times.append((time.perf_counter() - t) / 20 * 1000)
                lat[mname] = round(statistics.median(times), 2)
            out["query_model_calls"][key] = book.model_calls - before
            out["results"][key], out["latency_ms"][key] = res, lat
            if name == "graphrag":
                cases = []
                b1 = {r["qid"]: r for r in res["B1 BM25"]["per_q"]}
                for r in res["P1 提案のみ"]["per_q"]:
                    qid = r["qid"]; q = next(x for x in qset if x[0] == qid)
                    top = ms["P1 提案のみ"](q[1])[:1]
                    if not top: continue
                    did, text = docs[top[0]]
                    cases.append({"qid": qid, "q": q[1], "gold": sorted(q[2]), "P1_top": did, "P1_rank": r["rank"],
                                  "B1_rank": b1[qid]["rank"], "explain": [[a, b, n] for (a, b), n in explain(q[1], text, book)]})
                out["cases"][key] = cases
    json.dump(out, open("results/results_m3.json", "w"), ensure_ascii=False, indent=1)
    for key, res in out["results"].items():
        print(f"\n== {key} (n={out['n'][key]}, 質問時のモデル呼び出し={out['query_model_calls'][key]})")
        for mname, r in res.items():
            print(f"{mname:28s} " + " ".join(f"{k}={v:.3f}" for k, v in r["mean"].items()) + f"  {out['latency_ms'][key][mname]}ms")
    print(json.dumps(out["index"], ensure_ascii=False))


if __name__ == "__main__":
    main()
