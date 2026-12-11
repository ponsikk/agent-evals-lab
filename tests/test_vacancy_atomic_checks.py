"""Regression tests for compound criteria using fixed model output."""

import unittest
from io import BytesIO
from unittest.mock import AsyncMock, patch
from zipfile import ZipFile

from lab.vacancy_flow import audit, draft, extract
from lab.vacancy_review import Audit
from lab.vacancy_word import DOCUMENT, WORD, apply_edits

STACK = "Опыт с Docker, Kubernetes и AWS."


class VacancyAtomicChecks(unittest.IsolatedAsyncioTestCase):
    async def test_extract_keeps_each_named_tool_even_if_model_omits_one(self):
        payload = {"language": "ru", "requirements": [{
            "quote": STACK, "priority": "required", "category": "hard_skill",
            "sub_checks": ["Docker", "Kubernetes"],
        }]}
        with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
            ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(payload)
            result = await extract({"mode": "live", "text": STACK, "language": "auto"})
        self.assertEqual(result["criterion_sub_checks"], [["Docker", "Kubernetes", "AWS"]])

    async def test_extract_keeps_alternative_experience_paths_together(self):
        quote = "От 3 лет с Java или от 5 лет с Python."
        payload = {"language": "ru", "requirements": [{
            "quote": quote, "priority": "required", "category": "experience_duration",
            "sub_checks": ["3 лет", "Java", "5 лет", "Python"],
        }]}
        with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
            ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(payload)
            result = await extract({"mode": "live", "text": quote, "language": "auto"})
        self.assertEqual(result["criterion_sub_checks"], [[quote]])

    async def test_tool_alternatives_and_code_review_get_separate_statuses(self):
        for tools, quality, language in (
            ("Практики с Claude Code, Codex или аналогами", "проверки качества AI-кода.", "ru"),
            ("Experience with Claude Code, Codex or equivalent tools", "reviewing AI-generated code.", "en"),
        ):
            with self.subTest(language=language):
                quote = tools + (" и " if language == "ru" else " and ") + quality
                criteria_payload = {"language": language, "requirements": [{
                    "quote": quote, "priority": "required", "category": "hard_skill",
                    "sub_checks": [quote],
                }]}
                draft_payload = {
                    "matches": [{"index": 1, "explanation": "", "sub_checks": [
                        {"check": tools, "status": "confirmed", "fact_id": "F1"},
                        {"check": quality, "status": "missing"},
                    ]}],
                    "resume": "Synthetic profile", "letter": "Synthetic letter",
                }
                state = {
                    "mode": "live", "text": quote, "language": "auto", "ranked": [["F1"]],
                    "facts": {"F1": "Used Codex to generate Python scripts."},
                }
                with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
                    payloads = iter((criteria_payload, draft_payload))
                    ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(next(payloads))
                    criteria = await extract(state)
                    result = await draft({**state, **criteria})
                self.assertEqual(criteria["criterion_sub_checks"], [[tools, quality]])
                match = result["draft"]["matches"][0]
                self.assertEqual(match["status"], "partial")
                self.assertEqual(
                    [(atom["status"], atom["fact_id"]) for atom in match["sub_checks"]],
                    [("confirmed", "F1"), ("missing", None)],
                )

    async def test_android_fact_cannot_confirm_mobile_backend(self):
        quote = "Опыт разработки бэкэнда для мобильных приложений"
        state = {
            "mode": "live", "language": "ru", "criteria": [quote],
            "criterion_sub_checks": [[quote]], "ranked": [["F1", "F2"]],
            "facts": {
                "F1": "Разработал ядро Android-приложения на Kotlin и сохранял данные.",
                "F2": "Реализовал серверный API для мобильного приложения.",
            },
        }
        for fact_id, status in (("F1", "gap"), ("F2", "matched")):
            with self.subTest(fact_id=fact_id):
                payload = {
                    "matches": [{"index": 1, "explanation": "Разработал бэкенд приложения.",
                                 "sub_checks": [{"check": quote, "status": "confirmed", "fact_id": fact_id}]}],
                    "resume": "Учебный профиль", "letter": "Учебное письмо",
                }
                with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
                    ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(payload)
                    result = await draft(state)
                match = result["draft"]["matches"][0]
                self.assertEqual(match["status"], status)
                if status == "gap":
                    self.assertEqual(match["facts"], [])
                    self.assertEqual(match["explanation"], "")
                    self.assertEqual(match["sub_checks"][0]["status"], "needs_clarification")

    async def test_data_layer_design_keeps_context_beyond_sql_and_redis(self):
        quote = "Проектирование слоёв данных на SQL и Redis для инвентаря и игровых рейтингов."
        payload = {"language": "ru", "requirements": [{
            "quote": quote, "priority": "required", "category": "responsibility",
            "sub_checks": ["SQL", "Redis"],
        }]}
        state = {
            "mode": "live", "text": quote, "language": "auto", "ranked": [["F1", "F2"]],
            "facts": {
                "F1": "Backend: PostgreSQL, Redis и Docker.",
                "F2": "Спроектировал слои данных на PostgreSQL и Redis для инвентаря и игровых рейтингов.",
            },
        }
        with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
            ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(payload)
            criteria = await extract(state)
        for design_source, status, design_status in (
            ("F1", "partial", "needs_clarification"),
            ("F2", "matched", "confirmed"),
        ):
            with self.subTest(design_source=design_source):
                response = {
                    "matches": [{"index": 1, "explanation": "", "sub_checks": [
                        {"check": "SQL", "status": "confirmed", "fact_id": "F1"},
                        {"check": "Redis", "status": "confirmed", "fact_id": "F1"},
                        {"check": quote, "status": "confirmed", "fact_id": design_source},
                    ]}],
                    "resume": "Учебный профиль", "letter": "Учебное письмо",
                }
                with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
                    ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(response)
                    result = await draft({**state, **criteria})
                match = result["draft"]["matches"][0]
                self.assertEqual(match["status"], status)
                self.assertEqual(criteria["criterion_sub_checks"], [["SQL", "Redis", quote]])
                self.assertEqual(
                    [check["status"] for check in match["sub_checks"]],
                    ["confirmed", "confirmed", design_status],
                )

    async def test_mixed_cloud_stack_splits_and_checks_one_cloud_fact(self):
        quote = "Уверенная работа с реляционными базами данных, Redis, Docker и AWS, Azure или GCP."
        cloud = "AWS, Azure или GCP"
        skills = ["реляционными базами данных", "Redis", "Docker"]
        extraction = {"language": "ru", "requirements": [{
            "quote": quote, "priority": "required", "category": "hard_skill", "sub_checks": [quote],
        }]}
        state = {
            "mode": "live", "text": quote, "language": "auto", "ranked": [["F1", "F2"]],
            "facts": {"F1": "Работал с PostgreSQL, Redis и Docker.", "F2": "Развернул приложение в Azure."},
        }
        with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
            ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(extraction)
            criteria = await extract(state)
        self.assertEqual(criteria["criterion_sub_checks"], [[*skills, cloud]])
        for cloud_status, fact_id, expected, resolved in (
            ("missing", None, "partial", "missing"),
            ("confirmed", "F1", "partial", "needs_clarification"),
            ("confirmed", "F2", "matched", "confirmed"),
        ):
            with self.subTest(fact_id=fact_id):
                payload = {
                    "matches": [{"index": 1, "explanation": "", "sub_checks": [
                        *[{"check": skill, "status": "confirmed", "fact_id": "F1"} for skill in skills],
                        {"check": cloud, "status": cloud_status, "fact_id": fact_id},
                    ]}],
                    "resume": "Учебный профиль", "letter": "Учебное письмо",
                }
                with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
                    ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(payload)
                    result = await draft({**state, **criteria})
                match = result["draft"]["matches"][0]
                self.assertEqual(match["status"], expected)
                self.assertEqual([a["status"] for a in match["sub_checks"]], ["confirmed"] * 3 + [resolved])
                self.assertEqual(match["facts"], ["F1", "F2"] if expected == "matched" else ["F1"])

    async def test_extract_restores_the_required_stack_from_a_truncated_quote(self):
        payload = {"language": "ru", "requirements": [{
            "quote": "Опыт с Docker, Kubernetes", "priority": "required", "category": "hard_skill",
            "sub_checks": ["Docker", "Kubernetes"],
        }]}
        with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
            ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(payload)
            result = await extract({"mode": "live", "text": f"Обязательно: {STACK}", "language": "auto"})
        self.assertEqual(result["criteria"], [STACK])
        self.assertEqual(result["criterion_sub_checks"], [["Docker", "Kubernetes", "AWS"]])

    async def test_proposal_source_is_checked_before_audit_without_changing_the_match(self):
        quote = "Support a live product"
        original = "Maintained a live service."
        proposal = "Maintained a live service for its users."
        state = {
            "mode": "live", "language": "en", "criteria": [quote],
            "criterion_sub_checks": [[quote]],
            "facts": {"F10": original, "F7": "Built an internal prototype."},
            "ranked": [["F10", "F7"]],
        }
        payload = {
            "matches": [{
                "index": 1, "explanation": "",
                "sub_checks": [{"check": quote, "status": "confirmed", "fact_id": "F10"}],
                "proposal": proposal,
            }],
            "resume": "Synthetic profile", "letter": "Synthetic letter",
        }
        for source in ("F7", "F10", ""):
            with self.subTest(source=source):
                payload["matches"][0]["proposal_fact"] = source
                with (
                    patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask,
                    patch("lab.vacancy_flow.trace.emit") as emit,
                ):
                    ask.side_effect = lambda role, schema, prompt, data: (
                        Audit(issues=[]) if schema is Audit else schema.model_validate(payload)
                    )
                    result = await draft(state)
                    reviewed = await audit({**state, **result})
                match = result["draft"]["matches"][0]
                self.assertEqual((match["status"], match["facts"]), ("matched", ["F10"]))
                self.assertEqual(match["sub_checks"][0]["fact_id"], "F10")
                self.assertEqual(reviewed["issues"], [])
                if source == "F7":
                    self.assertEqual((match["proposal"], match["proposal_fact"]), ("", ""))
                    emit.assert_any_call(
                        "Python", "Правка исключена: нет подтверждающей исходной строки",
                        требование=1, предложенный_факт="F7", подтверждённые_факты=["F10"],
                    )
                else:
                    template = BytesIO()
                    with ZipFile(template, "w") as archive:
                        archive.writestr("[Content_Types].xml", "<Types/>")
                        archive.writestr(
                            DOCUMENT,
                            f'<w:document xmlns:w="{WORD}"><w:body><w:p><w:r>'
                            f'<w:t>{original}</w:t></w:r></w:p></w:body></w:document>',
                        )
                    edited, count = apply_edits(template.getvalue(), {**state, **result})
                    self.assertEqual(count, 1)
                    with ZipFile(BytesIO(edited)) as archive:
                        self.assertIn(proposal, archive.read(DOCUMENT).decode())

    async def test_partial_match_cannot_add_unverified_technology_to_edit(self):
        state = {
            "mode": "live", "language": "ru", "criteria": [STACK],
            "criterion_sub_checks": [["Docker", "Kubernetes", "AWS"]],
            "facts": {"F1": "Использовал Docker и Kubernetes."}, "ranked": [["F1"]],
        }
        payload = {
            "matches": [{
                "index": 1, "explanation": "Оценка опыта", "proposal_fact": "F1",
                "proposal": "Использовал Docker и Kubernetes в AWS.",
                "sub_checks": [
                    {"check": skill, "status": "confirmed", "fact_id": "F1"}
                    for skill in ("Docker", "Kubernetes", "AWS")
                ],
            }],
            "resume": "Опыт работы", "letter": "Готов обсудить",
        }
        with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
            ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(payload)
            result = await draft(state)
        match = result["draft"]["matches"][0]
        self.assertEqual(match["status"], "partial")
        self.assertEqual(match["sub_checks"][2]["status"], "needs_clarification")
        self.assertIsNone(match["sub_checks"][2]["fact_id"])
        self.assertFalse(match["proposal"])
        self.assertFalse(match["proposal_fact"])

    async def test_direct_usage_confirms_technology_separately_from_duration(self):
        quote = "Коммерческий опыт разработки на TypeScript от 5 лет"
        state = {
            "mode": "live", "language": "ru", "criteria": [quote],
            "criterion_sub_checks": [["TypeScript", "от 5 лет"]], "ranked": [["F1"]],
        }
        payload = {
            "matches": [{
                "index": 1, "explanation": "Требуется пять лет, TypeScript не подтвержден.",
                "sub_checks": [
                    {"check": "TypeScript", "status": "missing"},
                    {"check": "от 5 лет", "status": "missing"},
                ],
            }],
            "resume": "Опыт работы", "letter": "Готов обсудить",
        }
        for evidence, expected, refs in (
            ("Два года разрабатывал интерфейсы на TypeScript в коммерческом проекте.", "partial", ["F1"]),
            ("Не разрабатывал интерфейсы на TypeScript.", "gap", []),
            ("В проекте коллеги использовали TypeScript.", "gap", []),
        ):
            with self.subTest(evidence=evidence):
                with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
                    ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(payload)
                    result = await draft({**state, "facts": {"F1": evidence}})
                match = result["draft"]["matches"][0]
                self.assertEqual(match["status"], expected)
                self.assertEqual(match["facts"], refs)
                self.assertEqual(match["sub_checks"][1]["status"], "missing")
                if refs:
                    self.assertEqual(match["sub_checks"][0]["status"], "confirmed")
                    self.assertEqual(match["explanation"], "")

    async def test_status_is_computed_from_confirmed_atoms(self):
        state = {
            "mode": "live", "language": "ru", "criteria": [STACK],
            "criterion_sub_checks": [["Docker", "Kubernetes", "AWS"]],
            "facts": {"F1": "Использовал Docker и Kubernetes.", "F2": "Деплоил в AWS."},
            "ranked": [["F1", "F2"]],
        }
        docker = {"check": "Docker", "status": "confirmed", "fact_id": "F1"}
        kube = {"check": "Kubernetes", "status": "confirmed", "fact_id": "F1"}
        unknown = {"check": "AWS", "status": "confirmed", "fact_id": "F9"}
        aws = {"check": "AWS", "status": "confirmed", "fact_id": "F2"}
        for replies, expected, statuses, refs in (
            ([docker, kube, unknown], "partial", ["confirmed", "confirmed", "needs_clarification"], ["F1"]),
            ([docker, kube, aws], "matched", ["confirmed"] * 3, ["F1", "F2"]),
            ([], "gap", ["needs_clarification"] * 3, []),
        ):
            with self.subTest(expected=expected):
                payload = {
                    "matches": [{"index": 1, "explanation": "Оценка опыта", "sub_checks": replies}],
                    "resume": "Опыт работы", "letter": "Готов обсудить",
                }
                with patch("lab.vacancy_flow.ask", new_callable=AsyncMock) as ask:
                    ask.side_effect = lambda role, schema, prompt, data: schema.model_validate(payload)
                    result = await draft(state)
                match = result["draft"]["matches"][0]
                self.assertEqual(match["status"], expected)
                self.assertEqual(match["facts"], refs)
                self.assertEqual([check["status"] for check in match["sub_checks"]], statuses)
