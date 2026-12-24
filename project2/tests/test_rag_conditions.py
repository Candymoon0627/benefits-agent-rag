import unittest

from evals.rag_conditions import branches, conditions, time_constraints


class ConditionPromptTests(unittest.TestCase):
    def test_shared_premise_is_attached_to_each_named_branch(self):
        question = "按 Plus 手册，昨天收到拒绝信。甲案的理赔已有14个月，乙案上月提交但距服务日26个月。请分别核对。"
        rows = branches(question)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all("昨天收到拒绝信" in row for row in rows))
        self.assertIn("甲案", rows[0])
        self.assertIn("乙案", rows[1])

    def test_time_clause_is_preserved_as_ambiguity(self):
        pages = {"standard:p98": "服务必须在计划有效期内提供并付款，且发生在员工加入计划之前。"}
        result = conditions("距今八个月，哪边还在窗口？投保前条件会影响资格吗？", pages)
        self.assertIn("时间条件能否同时成立", result)
        self.assertIn("standard:p98", result)

    def test_opening_service_context_is_answered(self):
        pages = {
            "standard:p57": "会员还可以获得出院后远程医疗护理和慢性病管理服务。",
            "standard:p44": "要获得处方药保障，会员必须使用首选药房。",
        }
        result = conditions("我在安排出院后复诊。Standard 可以把处方送到药房吗？", pages)
        self.assertIn("开头描述的服务情境也是需求", result)
        self.assertIn("standard:p57", result)


if __name__ == "__main__":
    unittest.main()
