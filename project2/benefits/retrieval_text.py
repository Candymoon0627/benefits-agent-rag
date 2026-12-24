"""Tokenization and query transformations shared by L1 replay and the runtime."""

import re
from functools import lru_cache

APPEAL_DIGITS = str.maketrans("一二三", "123")


def tokenize(text):
    import jieba
    return re.findall(r"[a-z]+(?:-[a-z]+)*|\d+(?:\.\d+)?|[\u4e00-\u9fff]+", " ".join(jieba.cut_for_search(text.lower())))


def make_tokenizer(stopwords, terms, subterms=None, *, normalize_appeals=False):
    stops = set(stopwords)
    # The default tokenizer already keeps whole English words, lowercased.
    protected = sorted((t for t in terms if not t.isascii()), key=len, reverse=True)
    pattern = re.compile("(" + "|".join(map(re.escape, protected)) + ")") if protected else None

    @lru_cache(maxsize=2048)
    def split(text):
        if normalize_appeals:
            # Keep the level attached to the appeal, including in "第 1 级：初次申诉".
            text = re.sub(r"(?<![0-9十])(?:第[ \t]*)?[一1][ \t]*级[ \t]*[：:]?[ \t]*初次申诉",
                          "第1级申诉 初次申诉", text)
            text = re.sub(r"(?<![0-9十])(?:第[ \t]*)?([一二三123])[ \t]*级[ \t]*申诉",
                          lambda m: "第" + m[1].translate(APPEAL_DIGITS) + "级申诉", text)
        parts = pattern.split(text) if pattern else [text]
        words = []
        for i, part in enumerate(parts):
            if i % 2:
                words.append(part)
                if subterms:
                    words.extend(subterms.get(part, ()))
            elif part:
                words.extend(word for word in tokenize(part) if word not in stops)
        return tuple(words)

    return split


def expand_query(text, split, synonyms, *, unique_additions=False):
    tokens = list(split(text))
    lower = text.lower()
    for word, additions in synonyms.items():
        if word.lower() in lower:
            for addition in additions:
                if addition not in text:
                    for token in split(addition):
                        if not unique_additions or token not in tokens:
                            tokens.append(token)
    return tuple(tokens)


def bm25_tokenizers(name, dictionaries):
    tuned = name == "combined_v2"
    split = make_tokenizer(dictionaries["stopwords"] if name in ("stopwords", "combined", "combined_v2") else [],
                           dictionaries["domain_terms"] if name in ("domain_terms", "combined", "combined_v2") else [],
                           dictionaries["subterms"] if tuned else None,
                           normalize_appeals=tuned and dictionaries.get("normalize_appeals", False))

    def query_tokens(text):
        if not tuned:
            return split(text)
        return expand_query(text, split, dictionaries["synonyms"],
                            unique_additions=dictionaries.get("unique_additions", False))

    return split, query_tokens


def g2_dense_query(query):
    # Use only the user's text, even in global replay. PerksPlus is a separate name.
    plans = set(re.findall(r"[a-z]+", query.lower())) & {"standard", "plus", "perksplus", "perks", "shared"}
    if plans not in ({"standard"}, {"plus"}):
        return query
    query = query.replace("报账", "提交理赔")
    if plans == {"standard"}:
        query = query.replace("自付上限", "最高自付费用").replace("共付额", "定额自付额")
        query = re.sub(r"除外责任(?=章节|专节|清单|列表)", "排除项目", query)
        query = query.replace("除外规定", "排除项目")
    return query


def expand_acronyms(query, acronyms):
    for short, full in acronyms.items():
        if full not in query:
            # Allow adjacent Chinese text, but skip parts of English words and IDs.
            pattern = rf"(?<![a-z0-9_-]){re.escape(short)}(?![a-z0-9_-])"
            query = re.sub(pattern, f"{full}（{short}）", query, count=1, flags=re.I | re.ASCII)
    return query


def g3_acronyms(words):
    return {"PHI": words["synonyms"]["PHI"][0], "EOB": "福利说明"}
