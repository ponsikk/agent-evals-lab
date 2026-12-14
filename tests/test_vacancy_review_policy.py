"""Regression fixture based on the Tech Lead Node.js review."""

import unittest
from unittest.mock import AsyncMock, patch

from pydantic import ValidationError

from lab.vacancy_flow import after_audit, audit, workflow
from lab.vacancy_review import Audit

CONFIRMATION = {
    "issue_type": "editorial_note",
    "field": "resume",
    "quote": "Руководил технической разработкой корпоративных AI-приложений",
    "fact_id": "F1",
    "comment": "F1 подтверждает руководство технической разработкой. Формулировка соответствует факту.",
}
CONFIRMED_GAP = {
    "issue_type": "confirmed_gap",
    "index": 2,
    "comment": "Опыт Node.js уже отмечен как пробел.",
}


def review_payload(*issues):
    return {"issues": list(issues), "needs_resume_update": False, "resume_reason": "Правки не нужны."}


def state():
    return {
        "mode": "live",
        "language": "ru",
        "resume_review": True,
        "criteria": ["Техническое руководство", "Опыт Node.js"],
        "facts": {"F1": CONFIRMATION["quote"]},
        "ranked": [["F1"], []],
        "draft": {
            "matches": [
                {"index": 1, "status": "matched", "facts": ["F1"], "explanation": "Руководство подтверждено."},
                {"index": 2, "status": "gap", "facts": [], "explanation": "Подтверждения нет."},
            ],
            "resume": CONFIRMATION["quote"],
            "letter": "Готов обсудить опыт технического руководства.",
        },
    }


class ReviewPolicy(unittest.IsolatedAsyncioTestCase):
    async def test_confirmations_do_not_block_or_start_a_revision(self):
        payload = review_payload(CONFIRMATION, CONFIRMED_GAP)
        with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
            ask.side_effect = lambda role, schema, prompt, inputs: schema.model_validate(payload)
            result = await workflow.ainvoke(state())
        self.assertEqual(result["issues"], [])
        self.assertEqual(len(result["review_notes"]), 2)
        self.assertEqual([step["node"] for step in result["execution_steps"]], ["audit"])
        ask.assert_awaited_once()
        self.assertEqual(ask.await_args.args[0], "REVIEWER")

    async def test_mislabeled_confirmation_is_a_note_only_with_valid_references(self):
        item = {**CONFIRMATION, "issue_type": "unsupported_claim",
                "comment": "The resume states 'Led a team.' F1 confirms team leadership. This is supported."}
        for comment in (item["comment"], "F1 подтверждает опыт. Утверждение подтверждено."):
            review = Audit.model_validate(review_payload({**item, "comment": comment}))
            with patch("lab.vacancy_flow.ask", new=AsyncMock(return_value=review)) as ask:
                result = await workflow.ainvoke(state())
            ask.assert_awaited_once()
            self.assertEqual(result["issues"], [])
            self.assertEqual(result["review_notes"][0]["reference"], "explicit_confirmation")

        for changes in (
            {"comment": "F1 confirms leadership but not duration. This is supported."},
            {"comment": "F1 confirms leadership. Duration is invented. This is supported."},
            {"comment": "F1 confirms leadership. This is not supported."},
            {"comment": "F2 confirms leadership. This is supported."},
            {"issue_type": "role_mismatch"}, {"fact_id": "F99"}, {"quote": "Missing quote"},
        ):
            with self.subTest(changes=changes):
                review = Audit.model_validate(review_payload({**item, **changes}))
                with patch("lab.vacancy_flow.ask", new=AsyncMock(return_value=review)):
                    result = await audit(state())
                self.assertEqual(len(result["issues"]), 1)
                self.assertEqual(result["review_notes"], [])

    async def test_each_actionable_type_still_blocks_and_routes_to_the_author(self):
        blockers = (
            {
                "issue_type": "unsupported_claim",
                "field": "letter",
                "quote": "Работал удалённо",
                "comment": "Удалённая работа не подтверждена.",
            },
            {
                "issue_type": "role_mismatch",
                "field": "resume",
                "quote": "Руководил разработкой в ранней роли",
                "fact_id": "F1",
                "comment": "Опыт перенесён в другую роль.",
            },
            {
                "issue_type": "status_disagreement",
                "index": 1,
                "expected_status": "partial",
                "comment": "Для полного совпадения данных недостаточно.",
            },
        )
        for issue in blockers:
            with self.subTest(issue_type=issue["issue_type"]):
                current = state()
                current["draft"]["letter"] = "Работал удалённо."
                current["draft"]["resume"] += ". Руководил разработкой в ранней роли."
                review = Audit.model_validate(review_payload(issue, CONFIRMATION))
                with patch("lab.vacancy_flow.ask", new=AsyncMock(return_value=review)):
                    result = await audit(current)
                self.assertEqual(len(result["issues"]), 1)
                self.assertIn(issue["comment"], result["issues"][0])
                self.assertEqual(result["review_reference_errors"], [])
                self.assertEqual(after_audit({**current, **result}), "revise")

    async def test_reviewer_disputes_atoms_instead_of_the_computed_status(self):
        current = state()
        current["draft"]["matches"][0].update(status="partial", sub_checks=[
            {"check": "Техническое руководство", "status": "confirmed", "fact_id": "F1"},
            {"check": "от 5 лет", "status": "missing", "fact_id": None},
        ])
        issue = {
            "issue_type": "status_disagreement", "index": 1,
            "comment": "Пять лет не подтверждены.",
        }
        aggregate = Audit.model_validate(review_payload({**issue, "expected_status": "gap"}))
        with patch("lab.vacancy_flow.ask", new=AsyncMock(return_value=aggregate)):
            result = await audit(current)
        self.assertEqual(result["issues"], [])

        unlinked = Audit.model_validate(review_payload({
            **issue, "quote": "Общий статус требования", "expected_atom_status": "missing",
        }))
        with patch("lab.vacancy_flow.ask", new=AsyncMock(return_value=unlinked)):
            result = await audit(current)
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["review_notes"][0]["reference"], "unresolved_atom")

        atomic = Audit.model_validate(review_payload({
            **issue, "atom_index": 1, "expected_atom_status": "missing",
            "comment": "Цитата описывает другую роль.",
        }))
        with patch("lab.vacancy_flow.ask", new=AsyncMock(return_value=atomic)):
            result = await audit(current)
        self.assertEqual(len(result["issues"]), 1)
        self.assertIn("Техническое руководство", result["issues"][0])
        self.assertEqual(after_audit({**current, **result}), "revise")

    def test_reviewer_cannot_submit_an_is_blocking_flag(self):
        Audit.model_validate(review_payload(CONFIRMATION))
        for payload in (
            review_payload({**CONFIRMATION, "is_blocking": True}),
            {**review_payload(CONFIRMATION), "is_blocking": True},
        ):
            with self.assertRaises(ValidationError):
                Audit.model_validate(payload)
