"""Offline contracts for the architecture comparison."""

from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from benefits.common import ROOT, digest, read_json, write_json
from benefits.model import Budget, Model
from evals import run_architecture_comparison as comparison
from tests.test_agent import evidence, search_call


class ExplorationDataTests(unittest.TestCase):
    def test_questions_are_unchanged_and_grading_is_separate(self):
        data = ROOT / "evals/datasets"
        questions = read_json(data / "architecture_questions_v1_1.json")["cases"]
        rubric = read_json(data / "architecture_rubric_v1_1.json")["cases"]
        # Canonical digest of the original 07a cases, including the scripted replies.
        self.assertEqual(digest(questions), "7379c02b0c5cbeb3d310ae13b92da466616b9a2053093fdaa47165ea9b002c40")
        ids = [q["case_id"] for q in questions]
        self.assertEqual(len(set(ids)), 30)
        self.assertEqual(ids, [x["case_id"] for x in rubric])
        self.assertEqual(Counter(x["difficulty"] for x in rubric), {"简单": 15, "中等": 9, "复杂": 6})
        self.assertEqual(Counter(x["risk"] for x in rubric), {"高": 21, "一般": 9})
        self.assertEqual(sum(1 + len(q["followups"]) for q in questions), 33)

    def test_revised_evidence_and_provenance(self):
        rows = read_json(ROOT / "evals/datasets/architecture_rubric_v1_1.json")["cases"]
        cases = {x["case_id"]: x for x in rows}
        groups = {key: x["evidence_groups"] for key, x in cases.items()}
        self.assertIn(["standard:p50"], groups["C01"])
        self.assertIn(["standard:p39"], groups["C01"])
        self.assertEqual(groups["M09"], [])
        self.assertEqual(groups["C06"], [["plus:p20"]])
        self.assertEqual(groups["S14"], [["standard:p13"]])
        for page in ("plus:p48", "plus:p69", "plus:p70"):
            self.assertIn([page], groups["C05"])
        self.assertEqual((cases["M06"]["source"], cases["M06"]["scenario_source"]), ("L1-006", "TASK-19"))


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.ledger = self.root / "test.sqlite"
        self.case = {"case_id": "private-id", "initial_user_message": "帮我了解一下健康计划。",
                     "followups": ["补充信息XYZ，只考虑个人保障。"], "required": "private-rubric"}
        self.requests = []
        self.search = Mock(trace=[], index_id="fixture", scope="fixture", default_k=6)
        self.search.search.return_value = [
            dict(evidence("plus"), rank=i, score=0.1, bm25_rank=i, dense_rank=i,
                 bm25_score=2, dense_score=0.5, citation_id=f"plus:p13:{i}") for i in (1, 2)]
        self.create = Mock(side_effect=self.respond)
        self.factory = self.enterContext(patch("evals.run_tasks_v1.Model", side_effect=self.offline_model))

    def offline_model(self):
        model = Model.__new__(Model)
        model.settings = dict(model="deepseek-flash", budget_cny=10, input_usd_per_million=0.3,
                              output_usd_per_million=1.2, usd_cny=8)
        model.budget = Budget(self.ledger, model.settings)
        model.client = Mock()
        model.client.chat.completions.create = self.create
        return model

    def respond(self, **request):
        self.requests.append(request)
        content = "已收到。"
        if "response_format" in request:
            content = '{"query":"了解健康计划","plan_id":null}'
        elif "tools" in request:
            content = '{"ask":["population"]}'
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10),
                               choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=[]),
                                                        finish_reason="stop")])

    def trial(self, group, ceiling=2):
        return comparison.run_case(self.case, group, self.root, self.search, ceiling, "off")

    def test_dry_schedule_never_opens_a_model_and_refuses_overwrite(self):
        index = self.root / "index.json"
        write_json(index, {"index_id": comparison.INDEX})
        with patch.object(comparison, "active_index_manifest", return_value=index):
            for batch, counts in [("pilot", (15, 21)), ("exploration", (90, 99))]:
                folder = self.root / batch
                argv = ["--dry-run", "--batch", batch, "--output", str(folder)]
                comparison.main(argv)
                manifest = read_json(folder / "run_manifest.json")
                self.assertEqual((manifest["tasks"], manifest["turns"]), counts)
                self.assertEqual([row[1] for row in manifest["schedule"][:3]], ["ABC", "BCA", "CAB"])
                with self.assertRaises(FileExistsError):
                    comparison.main(argv)
        self.factory.assert_not_called()
        self.assertFalse(self.ledger.exists())

    def test_validation_dry_run_pins_inputs_and_rotates_all_arms(self):
        index = self.root / "index.json"
        write_json(index, {"index_id": comparison.INDEX})
        folder = self.root / "validation"
        argv = ["--dry-run", "--batch", "validation80", "--output", str(folder)]
        with patch.object(comparison, "active_index_manifest", return_value=index), \
                patch.object(comparison, "VALIDATION_INDEX_HASH", digest(index.read_bytes())), \
                patch.object(comparison, "Retriever") as retriever, patch("sqlite3.connect") as db:
            comparison.main(argv)
            manifest = read_json(folder / "run_manifest.json")
            questions = read_json(folder / "questions.json")["cases"]
            self.assertEqual((manifest["tasks"], manifest["turns"]), (240, 285))
            self.assertEqual(len({q["case_id"] for q in questions}), 80)
            self.assertTrue(all(set(q) == {"case_id", "initial_user_message", "followups"} for q in questions))
            self.assertEqual(Counter(row[1] for row in manifest["schedule"]), {"ABC": 27, "BCA": 27, "CAB": 26})
            self.assertEqual(Counter(x["difficulty"] for x in read_json(folder / "rubric.json")["cases"]),
                             {"简单": 16, "中等": 24, "复杂": 40})
            with self.assertRaises(FileExistsError):
                comparison.main(argv)
            write_json(index, {"index_id": comparison.INDEX, "changed": True})
            with self.assertRaisesRegex(ValueError, "index checksum"):
                comparison.main(argv[:-1] + [str(self.root / "changed")])
            db.assert_not_called()
            retriever.assert_not_called()
        self.factory.assert_not_called()

    def test_validation_refuses_changed_questions_or_rubric(self):
        for name in ("questions", "rubric"):
            files = [comparison.DATA / f"architecture_validation_{key}_v2.json" for key in ("questions", "rubric")]
            for path in files:
                (self.root / path.name).write_bytes(path.read_bytes() + (b" " if name in path.name else b""))
            with patch.object(comparison, "DATA", self.root), self.assertRaisesRegex(ValueError, name + " checksum"):
                comparison.main(["--live", "--batch", "validation80", "--budget-cny", "22"])
        self.factory.assert_not_called()

    def test_live_requires_valid_explicit_cap(self):
        with patch("sys.stderr"):
            for batch, over in [("pilot", "2.01"), ("exploration", "6.01"), ("validation80", "22.01")]:
                for args in [[], ["--budget-cny", "0"], ["--budget-cny", over], ["--budget-cny", "nan"]]:
                    with self.assertRaises(SystemExit):
                        comparison.main(["--live", "--batch", batch, *args])
        self.factory.assert_not_called()

    def test_same_visible_history_no_leaks_and_blind_first_answers(self):
        comparison.run_batch([(self.case, "ABC")], self.root, self.search, 2, "off")
        progress = read_json(self.root / "progress.json")
        self.assertEqual([x["execution"] for x in progress], ["completed"] * 3)
        self.assertEqual([x["calls"] for x in progress], [2, 4, 2])
        self.assertEqual(len({x["run_id"] for x in progress}), 3)
        self.assertEqual(self.search.search.call_count, 2)
        self.search.search.assert_called_with("了解健康计划", None, 6, diagnostics=True)
        for idx, request in enumerate(self.requests):
            body = json.dumps(request["messages"], ensure_ascii=False)
            for marker in ("private-id", "private-rubric", "Source example."):
                self.assertNotIn(marker, body)
            self.assertEqual("补充信息XYZ" in body, idx in (1, 4, 5, 7))
            self.assertEqual("中文示例" in body, idx in (3, 5))
            self.assertEqual((request["temperature"], request["extra_body"]["thinking"]["type"]), (0, "disabled"))
            if idx in (0, 2, 3, 6):
                self.assertNotIn("已收到。", body)
            if idx in (1, 4, 5):
                self.assertIn("已收到。", body)
        blind = read_json(self.root / "blind.json")
        self.assertEqual({x["id"] for x in blind}, set(read_json(self.root / "key.json")))
        for row in blind:
            self.assertEqual(set(row), {"id", "case_id", "turns"})
            self.assertEqual([x["user"] for x in row["turns"]], [self.case["initial_user_message"], *self.case["followups"]])
            self.assertTrue(all(set(x) == {"user", "reply"} for x in row["turns"]))
        b = read_json(self.root / "private-id/B/result.json")
        self.assertEqual(len(b["turns"][0]["chunks"]), 2)
        self.assertEqual(b["turns"][0]["visible_pages"], ["plus:p13"])
        self.assertAlmostEqual(b["estimated_cny"], 4 * (100 * 0.3 + 10 * 1.2) * 8 / 1e6)

    def test_bad_rewrite_falls_back_without_second_search_or_extra_call(self):
        self.search.search.return_value = []
        def malformed(**kwargs):
            response = self.respond(**kwargs)
            if "response_format" in kwargs:
                response.choices[0].message.content = '{"query":["one","two"],"plan_id":"plus"}'
            return response
        self.create.side_effect = malformed
        result = self.trial("B")
        self.assertEqual(result["calls"], 4)
        self.assertEqual(self.search.search.call_count, 2)
        last = result["turns"][-1]
        self.assertTrue(last["rewrite_fallback"])
        self.assertEqual(last["pages"], {})
        self.assertEqual(last["query"], " ".join([self.case["initial_user_message"], *self.case["followups"]]))

    def test_agent_search_and_native_trace_are_preserved(self):
        self.case.update(initial_user_message="比较两方案个人网内免赔额", followups=[])
        def tool_response(**kwargs):
            response = self.respond(**kwargs)
            if len(self.requests) == 1:
                response.choices[0].message = SimpleNamespace(content=None, tool_calls=[search_call("first")])
            return response
        self.create.side_effect = tool_response
        result = self.trial("C")
        self.assertEqual(result["execution"], "completed", result["turns"][0].get("error"))
        self.assertEqual(result["calls"], 2)
        event = result["turns"][0]["trace"][0]
        self.assertEqual(event["tool"], "search_benefits")
        self.assertEqual(result["turns"][0]["visible_pages"], ["plus:p13"])
        self.assertEqual(event["result"]["hits"][0]["chinese"], evidence("plus")["chinese"])

    def test_budget_block_and_timeout_issue_no_request(self):
        blocked = self.trial("B", 0.001)
        self.assertEqual((blocked["execution"], blocked["calls"]), ("budget_blocked", 0))
        with patch.object(comparison, "TIME_LIMIT", 0):
            self.assertEqual(self.trial("A")["execution"], "timeout")
        self.create.assert_not_called()

    def test_uncertain_failure_keeps_reservation_and_stops_batch(self):
        self.create.side_effect = TimeoutError()
        with self.assertRaisesRegex(RuntimeError, "budget review"):
            comparison.run_batch([(self.case, "BCA")], self.root, self.search, 2, "off")
        self.assertEqual(self.create.call_count, 1)
        result = read_json(self.root / "private-id/B/result.json")
        self.assertEqual(result["execution"], "error")
        self.assertGreater(result["reserved_cny"], 0)
        self.assertEqual(result["reserved_cny"], result["occupied_cny"])
        self.assertEqual(result["estimated_cny"], 0)
        self.assertEqual(result["turns"][0]["model_calls"][0]["usage"][0]["status"], "reserved")

    def test_second_task_does_not_inherit_previous_dialogue(self):
        self.trial("C")
        self.case.update(case_id="separate", initial_user_message="我想了解另一种保险。", followups=[])
        result = self.trial("C")
        self.assertEqual(result["calls"], 1)
        self.assertNotIn("补充信息XYZ", json.dumps(self.requests[-1], ensure_ascii=False))

    def test_previous_reservation_counts_towards_ceiling(self):
        budget = self.offline_model().budget
        reserved = budget.reserve("prior", "deepseek-flash", {}, 6000)
        budget.db.close()
        self.assertEqual(self.trial("A", 0.1)["execution"], "budget_blocked")
        self.create.assert_not_called()
        budget = self.offline_model().budget
        self.assertEqual(budget.db.execute("SELECT id,status FROM calls").fetchall(), [(reserved, "reserved")])
        budget.db.close()
