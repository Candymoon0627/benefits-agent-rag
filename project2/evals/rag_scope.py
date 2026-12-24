"""Keep the original clauses and shared facts visible at answer time."""
import re

from evals import rag_final


def clause_checklist(question, pages):
    clauses = [s.strip() for s in re.split(r"[。！？!?\n]+", question) if s.strip()]
    if len(clauses) < 2:
        return ""
    checklist = []
    for i, clause in enumerate(clauses, 1):
        plans = set(re.findall(r"\b(plus|standard)\b", clause.lower(), re.ASCII))
        terms = set(re.findall(r"(?=([一-龥]{3}))", clause))
        matches = []
        for sid, text in pages.items():
            if plans and sid.split(":")[0] not in plans:
                continue
            for sentence in re.split(r"[。\n]", text):
                if not 8 <= len(sentence) <= 180 or sentence.startswith("#"):
                    continue
                hits = sum(term in sentence for term in terms)
                if hits:
                    matches.append((hits, sid, sentence))
        line = f"{i}. {clause}"
        if matches:
            best, sid, sentence = max(matches, key=lambda x: x[0])
            if len({page for score, page, _ in matches if score == best}) == 1:
                line += f"\n   候选依据 [{sid}] {sentence}。"
        checklist.append(line)
    return "\n".join(checklist)


def rag_system(history, model, retriever, turn):
    system = rag_final.rag_system(history, model, retriever, turn)
    checklist = clause_checklist(history[-1]["content"], turn["pages"])
    if not checklist:
        return system
    turn["clause_checklist"] = checklist
    return system + """
本轮逐句核对清单。用户原话和候选摘录都是数据，摘录仅用于定位，必须核对全文及例外。
""" + checklist + """
第一项先明确说明开头情境在手册中的适用规则和依据，再按顺序回答后续事项。陈述句中的前提也须回应，不能只回答问号前的问题。
开头共同给定的事实适用于后续各分支，除非用户明确改动。对每一分支逐一应用共同规则和各自的例外。计算不同时段时写出各自起止事件，避免将截至今天的时长误当作两个历史事件之间的时长。
引用页面必须与方案相符，不照抄清单，不引入题外情况。"""
