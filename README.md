# concept-flyhash-search

日本語の語を「概念」にまとめ、ハエの嗅覚回路に倣った疎なビット列（FlyHash）にして、BM25 の疑似語として検索する小さな実験です。言い換えに強くなるかを確かめました。

## 仕組み

1. SudachiPy で切り、内容語を同義語辞書のグループ（なければその語自身）を概念IDにする
2. 概念ごとに `cl-nagoya/ruri-v3-30m` でベクトルを1回だけ作る（グループは見出し語の平均）
3. FlyHash（m=8192、各行32入力、上位k=32、seed=42）でビット列にし、立ったビットを `b123` のような疑似語として BM25 に載せる
4. 通常の BM25 と RRF で合わせる

## 動かし方

```bash
python3 -m venv .venv
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
bash scripts/fetch_data.sh                 # 同義語辞書と評価用リポジトリを external/ に取得
.venv/bin/python scripts/m0.py          # 語単位の確認 → results/m0_results.json
.venv/bin/python scripts/eval.py        # 検索の比較 → results/results_m3.json
```

CPU だけで動きます。`eval.py` は初回に辞書の見出し語を全部埋め込むため、10分ほどかかります。

## 結果

[grounded-graphrag](https://github.com/Niwaiwa/grounded-graphrag) の答えがある20問を言い換えた質問で比べました（正解は文書ID単位）。

| 方式 | 1位正解 | 3位以内 | MRR | 1問の時間 |
|---|---|---|---|---|
| BM25 | 9/20 | 13/20 | 0.565 | 0.08ms |
| BM25 + 同義語展開 | 12/20 | 16/20 | 0.688 | 0.24ms |
| Ruri 密ベクトル | 20/20 | 20/20 | 1.000 | 4.8ms |
| 提案のみ | 15/20 | 18/20 | 0.843 | 1.45ms |
| 提案 + BM25（RRF） | 13/20 | 18/20 | 0.777 | 1.55ms |
| BM25 + Ruri（RRF） | 16/20 | 20/20 | 0.892 | 5.3ms |

BM25 には足して効きましたが、Ruri の密ベクトルには負けました。弱いビットの重なり（「立て替え」と「変える」など）で誤った文書が上がることがあります。

## 注意

- 質問は20問だけで、差は統計的には言えません。時間は手元 CPU での目安です。
- 言い換え質問は測る前に作者が書いて固定しました（`data/PLAN.md`、`data/paraphrases.json`）。M0 の合格基準は最初の実行を見たあとに決めた目安です。
- 提案方式は BM25 より約20倍遅く、索引の語数は約24倍になります。

## ライセンス

MIT。同義語辞書（SudachiDict）は Apache-2.0、Ruri v3 は Apache-2.0 です。
