"""Synthetic evidence and metering regressions. No external model calls."""

import unittest
from unittest.mock import patch

from lab import vacancy_experiment as experiment, vacancy_flow as flow
from lab.vacancy_atoms import AtomicDraft, missing_action_source
from lab.vacancy_improvement import accepted_costs
from lab.vacancy_review import Audit


class StackEvidence(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.data = {
            "criteria": ["Redis", "Build a cache invalidation service"],
            "criterion_sub_checks": [["Redis"], ["Build a cache invalidation service"]],
            "facts": {"F1": "Example · Engineer (2020–2022) — Stack: Redis, Python, Git.",
                      "F2": "Implemented a cache invalidation service using Redis."},
            "ranked": [["F1"], ["F2"]], "language": "en", "mode": "live",
        }

    def response(self, fact):
        return AtomicDraft(matches=[
            dict(index=i, explanation="", sub_checks=[
                dict(check=q, status="confirmed", fact_id="F1" if i == 1 else fact)],
                 proposal="Built a cache invalidation service with Redis.",
                 proposal_fact="F1" if i == 1 else fact)
            for i, q in enumerate(self.data["criteria"], 1)
        ], resume="Redis", letter="I built a cache invalidation service with Redis.", letter_fact=fact)

    async def test_writer_and_revision_must_ground_the_letter_and_edits(self):
        with patch.object(flow, "ask", side_effect=[
            self.response("F1"), Audit(issues=[]), self.response("F2"), Audit(issues=[]),
        ]) as model:
            state = dict(self.data)
            state.update(await flow.draft(state))
            skill, action = state["draft"]["matches"]
            self.assertEqual((skill["status"], skill["facts"], skill["proposal"]), ("matched", ["F1"], ""))
            self.assertEqual((action["status"], action["facts"], action["proposal"]), ("gap", [], ""))
            self.assertIn("F1 lists tools", action["sub_checks"][0]["reason"])
            self.assertIsNone(action["sub_checks"][0]["fact_id"])
            state.update(await flow.audit(state))
            self.assertIn("F1", state["issues"][0])
            self.assertEqual(flow.after_audit(state), "revise")
            state.update(await flow.revise(state))
            state.update(await flow.audit(state))
            self.assertEqual(state["issues"], [])
            self.assertEqual(state["draft"]["matches"][1]["facts"], ["F2"])
            self.assertEqual(state["draft"]["letter_fact"], "F2")
            self.assertEqual(model.await_count, 4)

    def test_source_must_be_available_and_skills_are_still_allowed(self):
        text = "I deployed a service."
        facts = self.data["facts"]
        self.assertTrue(flow.letter_issue(dict(letter=text, letter_fact="F9"), facts))
        self.assertTrue(flow.letter_issue(dict(letter=text, letter_fact=""), facts))
        self.assertIsNone(flow.letter_issue(dict(letter=text), facts))  # archived report
        self.assertIsNone(flow.letter_issue(dict(letter="I would like to build services.", letter_fact=""), facts))
        self.assertIsNone(flow.letter_issue(dict(letter="My stack includes Redis.", letter_fact="F1"), facts))
        self.assertFalse(missing_action_source("Built a cache", "Stack: Redis, Python. Built a cache."))
        self.assertTrue(missing_action_source("Интегрировал сервис", "Стек: Python, Redis"))
        self.assertTrue(missing_action_source("Built a service", "Backend: Python, Redis. Tools: Git, Docker."))
        self.assertFalse(missing_action_source("Redis or Python", "Стек: Python, Redis"))

    def test_first_pass_deltas_exclude_retries_and_reused_search(self):
        def journal(calls):
            result = []
            for name, tokens in calls:
                result.extend([
                    dict(actor="test", message="Запрашиваем модель", details={"схема": name}),
                    dict(actor="test", message="Расход токенов",
                         details={"входные_токены": tokens-1, "выходные_токены": 1}),
                ])
            return result

        summary = dict(baseline_tokens=110, best_round=1, trials=[
            dict(number=1, parent=0, tokens=107, choice="direct_proof", accepted=True,
                 reused_search_tokens=10, reason="Quality")])
        original = journal([("RetrievalGrades", 10), ("AtomicDraft", 45), ("Audit", 55)])
        events = journal([("Proposal", 2), ("AtomicDraft", 40), ("Audit", 37),
                          ("AtomicDraft", 12), ("Audit", 8), ("Comparison", 15)])
        events.append(dict(actor="Оптимизатор", message="done", details={"number": 1}))
        experiment.restore_costs(summary, original, events)
        self.assertEqual(summary["best_first_pass"], 87)
        self.assertEqual(summary["best_search_tokens"], 10)
        self.assertIn("первый проход -23, повторы +20, автор -5, ревьюер -18", "\n".join(accepted_costs(summary)))
        self.assertIsNone(experiment.logged_cost(original[:-1]))
        self.assertIsNone(experiment.first_stage_costs([("AtomicDraft", 1)]))
