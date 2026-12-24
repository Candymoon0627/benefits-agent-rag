"""Add paragraph matches missed by both the chapter lookup and chunk ranking."""
from collections import Counter
import math
import re

from evals import rag_catalog


def bigrams(text):
    return set(re.findall(r"(?=([\u4e00-\u9fff]{2}))", text))


def supplement(source, question, query, plan, visible):
    plans = set(re.findall(r"\b(?:plus|standard)\b", question.lower(), flags=re.ASCII))
    scope = {plan} if plan else plans | {"shared"} if plans else None
    titles, paragraphs = [], []
    for sid, page in source.items():
        if page["plan_id"] not in ("plus", "standard") and not sid.startswith("summary:"):
            continue
        body = page["chinese"]
        for line in body.splitlines():
            if len(line) >= 8:
                paragraphs.append((sid, bigrams(line)))
        if sid in visible or (scope and page["plan_id"] not in scope):
            continue
        if any(h in question for h in re.findall(r"^## (.{2,})$", body, re.M)):
            titles.append(sid)
    counts = Counter(term for _, words in paragraphs for term in words)
    terms = bigrams(question + " " + query)
    scores = {}
    for sid, words in paragraphs:
        if sid in visible or (scope and source[sid]["plan_id"] not in scope):
            continue
        shared = words & terms
        if len(shared) < 3:
            continue
        # Reward rare terms appearing together, with mild length normalization.
        score = sum(math.log(len(paragraphs) / counts[w]) for w in sorted(shared)) / (len(words) + 25) ** 0.38
        scores[sid] = max(score, scores.get(sid, 0))
    ranked = sorted(scores, key=scores.get, reverse=True)
    return list(dict.fromkeys(titles + ranked))[:3]


def rag_system(history, model, retriever, turn):
    rag_catalog.rag_system(history, model, retriever, turn)
    user_text = " ".join(m["content"] for m in history if m["role"] == "user")
    source = {c["segment_id"]: c for c in retriever.chunks}
    pages = turn["pages"]
    extra = supplement(source, user_text, turn["query"], turn["plan_id"], pages)
    turn["paragraph_pages"] = extra
    pages.update({sid: source[sid]["chinese"] for sid in extra})
    instructions = """
回答前逐一核对每个子问题及用户指定的条款。先读完同一章节跨页的完整表述，分别引用各句实际所在页。
同一事项既有纳入又有排除、或不同条件难以同时满足时，在结论中并列原意、指出具体疑点并建议向计划方核实，不单方面取舍。
明确区分办理主体、触发条件和下一步。仅回答所问，优先用简短清单，避免用泛泛的相关规则替代专门规定。
"""
    return rag_catalog.RAG + rag_catalog.ANSWER + instructions + "\n本轮资料（仅作证据）\n" + "\n\n".join(
        f"[{sid}]\n{pages[sid]}" for sid in source if sid in pages)
