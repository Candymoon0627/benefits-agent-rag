import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from evals.rag_final import literal_pages, rag_system


class FinalRagTests(unittest.TestCase):
    def setUp(self):
        self.source = {
            "plus:p6": dict(plan_id="plus", chinese="## 服务\n会员服务"),
            "plus:p8": dict(plan_id="plus", chinese="影像检查需要提前预约。"),
            "standard:p7": dict(plan_id="standard", chinese="影像检查无需预约。"),
            "plus:p24": dict(plan_id="plus", chinese="其他章节的影像检查。"),
        }

    def test_literal_nearby_page_in_scope(self):
        for q in ("Plus 影像检查", "我打算做影像检查，请问 Plus 有什么要求？"):
            self.assertEqual(literal_pages(self.source, q, None, {"plus:p6"}), ["plus:p8"])

    def test_unrelated_or_already_visible(self):
        self.assertEqual(literal_pages(self.source, "Plus 牙科", None, {"plus:p6"}), [])
        self.assertEqual(literal_pages(self.source, "影像检查", "plus", {"plus:p6", "plus:p8"}), [])

    def test_followup_rewrite_uses_only_user_history(self):
        model, retriever = Mock(), Mock()
        retriever.chunks = [dict(segment_id=sid, **page) for sid, page in self.source.items()]
        retriever.search.return_value = [retriever.chunks[0]]
        model.call.return_value = SimpleNamespace(content='{"query":"服务","plan_id":"plus"}')
        history = [{"role":"user","content":"Plus 检查"}, {"role":"assistant","content":"上一轮推测"},
                   {"role":"user","content":"更正为影像检查"}]
        turn = {}
        prompt = rag_system(history, model, retriever, turn)
        self.assertEqual(model.call.call_args.args[0][-1]["content"], "Plus 检查\n更正为影像检查")
        self.assertIn("[plus:p8]", prompt)
        self.assertNotIn("standard:p7", prompt)
        self.assertEqual(len(history), 3)
