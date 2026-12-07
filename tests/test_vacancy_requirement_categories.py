"""Regression fixture based on Tech Lead Node.js extraction."""

import unittest
from unittest.mock import AsyncMock, patch

from pydantic import ValidationError

from lab.vacancy_flow import Criteria, Requirement, extract, search

REMOTE = "Удалёнка."
DOMAIN = "Продуктовая компания в домене iGaming."
DOMAIN_EXPERIENCE = "Опыт разработки в iGaming."
SUBSET = "Опыт работы с Kubernetes и AWS."
STACK = "Понимание DevOps-практик (Docker, K8s, AWS)."
PRODUCTION = "Эксплуатация Kubernetes в production не менее двух лет."
ROLES = "Руководство кросс-функциональной командой."


class RequirementCategories(unittest.IsolatedAsyncioTestCase):
    async def test_context_and_duplicate_technologies_do_not_reach_search(self):
        rows = [
            (REMOTE, "work_condition"),
            (DOMAIN, "company_domain"),
            (SUBSET, "hard_skill"),
            (STACK, "hard_skill"),
            (DOMAIN_EXPERIENCE, "hard_skill"),
            (PRODUCTION, "experience_duration"),
            (ROLES, "management"),
        ]
        response = {
            "language": "ru",
            "requirements": [
                {"quote": quote, "priority": "required", "category": category}
                for quote, category in rows
            ],
        }
        with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
            ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(response)
            selected = await extract({
                "text": "\n".join(quote for quote, _ in rows), "mode": "live", "language": "auto"
            })

        self.assertEqual(
            selected["vacancy_context"],
            [{"quote": REMOTE, "category": "work_condition"}, {"quote": DOMAIN, "category": "company_domain"}],
        )
        self.assertEqual(selected["criteria"], [STACK, DOMAIN_EXPERIENCE, PRODUCTION, ROLES])
        self.assertEqual(
            selected["criterion_categories"],
            ["hard_skill", "hard_skill", "experience_duration", "management"],
        )
        with patch("lab.vacancy_flow.call_search", new_callable=AsyncMock) as retrieve:
            retrieve.return_value = [{"fused": []} for _ in selected["criteria"]]
            await search({**selected, "fact_snapshot": "fixture"})
        retrieve.assert_awaited_once_with("fixture", selected["criteria"])

    async def test_weaker_priority_cannot_replace_required_skill(self):
        optional = "Желательно Kubernetes, AWS и Docker."
        required = "Kubernetes и AWS."
        result = {
            "requirements": [
                {"quote": optional, "priority": "preferred", "category": "hard_skill"},
                {"quote": required, "priority": "required", "category": "hard_skill"},
            ],
            "language": "ru",
        }
        with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
            ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(result)
            extracted = await extract({"text": optional + "\n" + required, "mode": "live", "language": "auto"})
        self.assertEqual(extracted["criteria"], [required, optional])
        self.assertEqual(extracted["priorities"], ["required", "preferred"])

    async def test_clear_optional_experience_is_kept_even_if_omitted_or_misclassified(self):
        optional = "Опыт в платёжном домене будет плюсом."
        text = f"{DOMAIN} Нужен Python. {optional}"
        required = {"quote": "Нужен Python.", "category": "hard_skill", "priority": "required"}
        company = {"quote": DOMAIN, "category": "company_domain", "priority": "preferred"}
        wrong_category = {"quote": optional, "category": "company_domain", "priority": "preferred"}
        for extra in ([], [wrong_category]):
            with self.subTest(extra=extra):
                with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
                    payload = {"requirements": [required, company, *extra], "language": "ru"}
                    ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(payload)
                    result = await extract({"text": text, "mode": "live", "language": "auto"})
                self.assertEqual(result["criteria"], ["Нужен Python.", optional])
                self.assertEqual(result["priorities"], ["required", "preferred"])
                self.assertEqual(result["vacancy_context"], [{"quote": DOMAIN, "category": "company_domain"}])

    def test_model_must_choose_a_category(self):
        with self.assertRaises(ValidationError):
            Requirement.model_validate({"quote": STACK, "priority": "required"})
        with self.assertRaises(ValidationError):
            Criteria.model_validate({
                "requirements": [{"quote": STACK, "priority": "required", "category": "anything"}],
            })
