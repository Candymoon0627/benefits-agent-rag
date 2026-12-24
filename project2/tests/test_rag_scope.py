import unittest

from evals.rag_scope import clause_checklist


class ClauseChecklistTests(unittest.TestCase):
    def test_includes_opening_statement_and_scoped_evidence(self):
        pages = {"plus:p6": "购买助听器前需取得批准。", "standard:p3": "助听器检查有次数限制。"}
        for premise in ("我要买助听器", "考虑买个助听器"):
            result = clause_checklist(premise + "。Standard 助听器怎么检查？", pages)
            self.assertIn("1. " + premise, result)
            self.assertIn("[standard:p3]", result.split("2. ")[1])
            self.assertNotIn("[plus:p6]", result.split("2. ")[1])

    def test_single_question_or_no_matches(self):
        self.assertEqual(clause_checklist("牙科报销吗？", {}), "")
        self.assertEqual(clause_checklist("今天通知。两项都可以吗？", {}), "1. 今天通知\n2. 两项都可以吗")
