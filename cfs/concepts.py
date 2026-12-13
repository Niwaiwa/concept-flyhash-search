"""Sudachi で切り、内容語を概念ID（同義語グループ or 単独語）に変える。"""
import csv
from functools import lru_cache
from sudachipy import Dictionary, SplitMode

DROP = {"助詞", "助動詞", "補助記号", "記号", "空白"}
_tok = Dictionary(dict="core").tokenizer()


KNOWN = set()


def load_groups(path="external/synonyms.txt"):
    """グループ番号(int) -> 見出し語の一覧（展開制御フラグ2は除く）。"""
    groups = {}
    for r in csv.reader(open(path, encoding="utf-8")):
        if len(r) >= 9 and r[0].strip() and r[2] != "2":
            groups.setdefault(int(r[0]), []).append(r[8])
    KNOWN.update(groups)
    return groups


def plain_tokens(text):
    """B1 の語: 助詞などを除いた正規化形。"""
    return [m.normalized_form() for m in _tok.tokenize(text, SplitMode.C)
            if m.part_of_speech()[0] not in DROP and m.surface().strip()]


def _content(m):
    p = m.part_of_speech()
    return p[0] in ("名詞", "動詞", "形容詞") and p[1] not in ("数詞", "非自立可能")


def _gids(m):
    return [g for g in m.synonym_group_ids() if g in KNOWN]


def units(text, use_synonyms=True):
    """内容語ごとに (表層, 概念IDの組)。概念IDは 'syn:123' か 'w:正規化形'。"""
    out = []
    for m in _tok.tokenize(text, SplitMode.C):
        if not _content(m):
            continue
        parts = [m]
        if use_synonyms and not _gids(m):
            subs = [s for s in m.split(SplitMode.A) if _content(s)]
            parts = subs if len(subs) > 1 else [m]
        for p in parts:
            gids = _gids(p) if use_synonyms else []
            ids = tuple(f"syn:{g}" for g in gids) or (f"w:{p.normalized_form()}",)
            out.append((p.surface(), ids))
    return out


@lru_cache(maxsize=None)
def headword_norms(word):
    return [m.normalized_form() for m in _tok.tokenize(word, SplitMode.C)
            if m.part_of_speech()[0] not in DROP]


def expand_query(text, groups):
    """B2: 質問の語に、同じグループの見出し語（正規化形）を足す。"""
    toks = plain_tokens(text)
    for m in _tok.tokenize(text, SplitMode.C):
        for g in m.synonym_group_ids():
            for w in groups.get(g, []):
                toks += headword_norms(w)
    return toks
