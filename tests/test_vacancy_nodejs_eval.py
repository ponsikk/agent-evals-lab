"""Check the Node.js regression gate against fixed graph output."""

from copy import deepcopy
import unittest

from lab.vacancy_eval_cases import CASES, check_regressions


class VacancyNodeEval(unittest.TestCase):
    def setUp(self):
        self.case = next(case for case in CASES if case.key == "tech-lead-nodejs")
        self.state = {
            "criteria": [
                "Коммерческий опыт разработки на TypeScript от 5 лет",
                "Знание Node.js и Nest.js",
                "Опыт с Docker, Kubernetes и AWS",
            ],
            "vacancy_context": [
                {"quote": "Продукт в домене iGaming", "category": "company_domain"},
                {"quote": "Удалённая работа", "category": "work_condition"},
            ],
            "draft": {"matches": [
                {"index": 1, "sub_checks": [
                    {"check": "TypeScript", "status": "confirmed", "fact_id": "F1"},
                    {"check": "Коммерческий", "status": "confirmed", "fact_id": "F1"},
                    {"check": "от 5 лет", "status": "missing", "fact_id": None},
                ]},
                {"index": 2, "sub_checks": [
                    {"check": "Node.js", "status": "missing", "fact_id": None},
                    {"check": "Nest.js", "status": "needs_clarification", "fact_id": None},
                ]},
                {"index": 3, "sub_checks": [
                    {"check": "Docker", "status": "confirmed", "fact_id": "F2"},
                    {"check": "Kubernetes", "status": "confirmed", "fact_id": "F2"},
                    {"check": "AWS", "status": "missing", "fact_id": None},
                ]},
            ]},
        }

    def test_expected_atoms_context_and_deduplication_pass(self):
        self.assertEqual(check_regressions(self.case, self.state), [])

    def test_context_leakage_tool_duplicate_and_false_experience_fail(self):
        state = deepcopy(self.state)
        state["criteria"].extend(["Домен iGaming", "Опыт Kubernetes и AWS"])
        state["vacancy_context"].pop()
        state["draft"]["matches"][0]["sub_checks"][2].update(status="confirmed", fact_id="F1")
        state["draft"]["matches"][2]["sub_checks"][2].update(status="confirmed", fact_id="F2")
        issues = check_regressions(self.case, state)
        self.assertEqual(
            {(issue["check"], issue["term"]) for issue in issues},
            {
                ("context_leak", "iGaming"), ("missing_context", "Удалённая"),
                ("duplicate_skill", "Kubernetes"), ("duplicate_skill", "AWS"),
                ("atomic_evidence", "5 лет"), ("atomic_evidence", "AWS"),
            },
        )
