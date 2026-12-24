"""Keep literal user terminology and cross-page evidence in the RAG comparison."""
import re

import jieba

from evals import rag_catalog, rag_paragraph


GUIDANCE = """
按用户原话的每项需求分行回答。用户给出的情境和前提也要核实，先说明该场景下能做什么，再说明费用、资格或结果有哪些独立限制。跨方案不可省略任一方案的服务场景。
核实后果时，匹配触发行为、承担方和受益方，优先引用同时说明条件和后果的原句。不要用主体不同的相似流程替代。
如涉及时间，先逐项写起算点、期限、换算到同一单位的比较，再下结论。时间窗口与实体资格分开判断。将同一条内的多个时间要求放在一条时间线上核对，若先后关系可能矛盾，必须点明歧义、并列原文并建议向计划方确认，不据此断言有无资格。
金额计算先写基数、特例和算式，再给结论。发出前检查各处结论一致，删除自问自答和纠错过程。
每项紧跟原页标识，逐条核对相邻页有无限制或不同说法。只答所问，简单题两三句即可。
"""


def literal_pages(source, question, plan, visible):
    """Expand uncommon words within a retrieved section, even if the rewrite dropped them."""
    terms = {w for w in jieba.cut(question) if re.fullmatch(r"[一-龥]{2,}", w)}
    scope = set(re.findall(r"\b(?:plus|standard)\b", question.lower(), re.ASCII))
    if plan:
        scope = {plan}
    eligible = {sid: page["chinese"] for sid, page in source.items()
                if (not scope or page["plan_id"] in scope) and page["plan_id"] in ("standard", "plus")}
    scores = {}
    for word in sorted(terms):
        matches = [sid for sid, body in eligible.items() if word in body]
        if not 1 <= len(matches) <= 4:
            continue
        for sid in matches:
            if sid in visible:
                continue
            doc, number = sid.split(":p")
            if any(f"{doc}:p{int(number) + offset}" in visible for offset in (-2, -1, 1, 2)):
                scores[sid] = scores.get(sid, 0) + len(word) / len(matches)
    return sorted(scores, key=lambda sid: (-scores[sid], sid))[:3]


def rag_system(history, model, retriever, turn):
    # The rewrite model needs the evolving request, without earlier generated answers.
    question = "\n".join(m["content"] for m in history if m["role"] == "user")
    rag_catalog.rag_system([{"role": "user", "content": question}], model, retriever, turn)
    source = {c["segment_id"]: c for c in retriever.chunks}
    pages = turn["pages"]
    extra = rag_paragraph.supplement(source, question, turn["query"], turn["plan_id"], pages)
    pages.update({sid: source[sid]["chinese"] for sid in extra})
    literal = literal_pages(source, question, turn["plan_id"], pages)
    pages.update({sid: source[sid]["chinese"] for sid in literal})
    turn.update(paragraph_pages=extra, literal_pages=literal)
    evidence = "\n\n".join(f"[{sid}]\n{pages[sid]}" for sid in source if sid in pages)
    return rag_catalog.RAG + rag_catalog.ANSWER + "\n本轮资料（仅作证据）\n" + evidence + "\n回答要求\n" + GUIDANCE
