"""Reproducible live pilot: clarify, resume, compare, calculate, save and export."""

import argparse
import json
import uuid
from datetime import datetime
from pathlib import Path

from benefits.agent import BenefitsAgent
from benefits.common import ROOT, write_json


def run_demo():
    thread = "pilot-" + uuid.uuid4().hex[:12]
    folder = ROOT / "output" / datetime.now().strftime("%m%d_%H%M%S_demo")
    folder.mkdir(parents=True, exist_ok=False)
    agent = BenefitsAgent()
    turns = []
    try:
        first = "我想比较 Plus 和 Standard 两种保险，帮我整理一份报告。"
        reply = agent.chat(first, actor="local-demo", thread_id=thread)
        turns.append({"user": first, **reply})
        write_json(folder / "turns.json", turns)
        if reply["report"] is not None or "？" not in reply["reply"] and "?" not in reply["reply"]:
            raise AssertionError("Broad request did not trigger clarification")
        retriever = agent.retriever
        agent.close()
        # A new instance must resume the same persisted conversation.
        agent = BenefitsAgent(retriever=retriever)
        second = ("仅为我本人比较，重点是初级诊疗门诊自付额、个人年度免赔额以及急诊/救护车保障。"
                  "请同时核对同一方案不同页的冲突。实际保费和全年总费用若未知就写明未知，不强行选方案。"
                  "另外请演示允许金额100美元、比例自付20%、假设已满足免赔额的算式，我明确仅作示例，不当作真实费率。"
                  "请保存任务并导出中文报告，附准备事项和待核清单。")
        reply = agent.chat(second, actor="local-demo", thread_id=thread)
        turns.append({"user": second, **reply})
        write_json(folder / "turns.json", turns)
        if not reply["report"] or not Path(reply["report"]["path"]).is_file():
            raise AssertionError("Agent did not export a real report")
        case = agent.store.load("local-demo", reply["case"]["case_id"])
        payload = case["payload"]
        plans = {row["plan_id"] for row in payload["searches"]}
        if not {"plus", "standard"} <= plans:
            raise AssertionError("One comparison plan was not searched")
        if not any(f["status"] == "conflict" for f in payload["findings"]):
            raise AssertionError("Known source conflicts were not retained")
        if not payload["calculations"] or payload["calculations"][0]["patient_cost"] != "20.00":
            raise AssertionError("Source example calculation failed")
        if not payload["unresolved"] or payload["status"] != "needs_review":
            raise AssertionError("Unknown policy information was not marked for review")
        try:
            agent.store.load("other-local-actor", case["case_id"])
        except PermissionError:
            pass
        else:
            raise AssertionError("Case isolation failed")
        write_json(folder / "case.json", case)
        summary = {"ok": True, "thread_id": thread, "resumed_after_restart": True,
                   "report": reply["report"], "status": payload["status"], "turns": len(turns),
                   "tool_calls": [entry["tool"] for entry in reply["trace"]],
                   "budget": agent.model.budget.summary(), "scope": getattr(agent.retriever, "scope", "index manifest scope"),
                   "index_id": getattr(agent.retriever, "index_id", None)}
        write_json(folder / "acceptance.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        agent.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use the authorized budgeted DeepSeek API")
    args = parser.parse_args()
    if not args.live:
        parser.error("Pass --live to run real budget-recorded model calls")
    run_demo()
