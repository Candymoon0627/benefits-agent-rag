import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from evals.rag_catalog import rag_system
from evals.rag_paragraph import supplement


class CatalogTest(unittest.TestCase):
    def run_query(self, question, raw):
        model, retriever = Mock(), Mock()
        retriever.chunks = [
            dict(segment_id="plus:p8", plan_id="plus", chinese="## 牙科\n治疗"),
            dict(segment_id="plus:p9", plan_id="plus", chinese="续页的限制"),
            dict(segment_id="standard:p8", plan_id="standard", chinese="## 牙科\n另一方案"),
            dict(segment_id="plus:p6", plan_id="plus", chinese="## 视力"),
        ]
        retriever.search.return_value = [retriever.chunks[-1]]
        model.call.return_value = SimpleNamespace(content=raw)
        turn = {}
        prompt = rag_system([{"role": "user", "content": question}], model, retriever, turn)
        model.call.assert_called_once()
        return prompt, turn

    def test_rephrased_with_continuation_and_invalid_references(self):
        for question in ("Plus 牙科有什么限制？", "Plus 补牙也有例外吗？"):
            prompt, turn = self.run_query(question, json.dumps(dict(
                query="牙科", plan_id="plus", pages=["P8", "P8", "S8", "P42", {}])))
            self.assertEqual(set(turn["pages"]), {"plus:p6", "plus:p8", "plus:p9"})
            self.assertIn("续页的限制", prompt)
            self.assertNotIn("另一方案", prompt)

    def test_comparison_and_unrelated_topic(self):
        _, turn = self.run_query("比较两份牙科保障", json.dumps(dict(
            query="牙科", plan_id=None, pages=["P8", "S8"])))
        self.assertIn("standard:p8", turn["pages"])
        _, turn = self.run_query("Plus 验光", json.dumps(dict(query="验光", plan_id="plus", pages=["P6"])))
        self.assertEqual(list(turn["pages"]), ["plus:p6"])

    def test_bad_rewrite_retains_search(self):
        _, turn = self.run_query("验光", "bad JSON")
        self.assertEqual(turn["query"], "验光")
        self.assertEqual(list(turn["pages"]), ["plus:p6"])

    def test_paragraph_match_respects_scope_and_visible_pages(self):
        source = {
            "plus:p3": dict(plan_id="plus", chinese="## 视力\n购买镜架请保留原始凭据。"),
            "standard:p4": dict(plan_id="standard", chinese="购买镜架请保留原始凭据。"),
            "standard:p5": dict(plan_id="standard", chinese="## 牙科\n义齿维修费用说明。"),
        }
        for q in ("Plus 购买镜架该保留什么凭据？", "购买镜架后，Plus 的原始凭据要留吗？"):
            self.assertEqual(supplement(source, q, "", None, {}), ["plus:p3"])
        self.assertEqual(supplement(source, "牙科", "", "standard", {}), ["standard:p5"])
        self.assertEqual(supplement(source, "牙科", "", "plus", {}), [])
        self.assertEqual(supplement(source, "购买镜架", "", "plus", {"plus:p3"}), [])
