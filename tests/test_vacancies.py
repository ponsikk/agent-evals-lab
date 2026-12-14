import asyncio
import json
import os
import tempfile
import unittest
from contextlib import closing
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from fastapi.testclient import TestClient

from lab import storage, vacancy_facts, web
from lab.vacancy_agentic_search import QueryRewrite, RetrievalGrades
from lab.vacancy_atoms import AtomicDraft, AtomicMatch, SubCheck
from lab.vacancy_flow import (
    Criteria, Draft, Match, Requirement, constrain_matches, preserve_explicit_skills,
)
from lab.vacancy_graph import entities, evidence_paths
from lab.vacancy_requirements import qualification_source
from lab.vacancy_review import Audit, ReviewIssue, review_findings
from lab.vacancy_sources import rvc_link, telegram_message
from lab.vacancy_tools import evidence_session
from lab.vacancy_word import DOCUMENT, WORD, apply_edits


class JobEvidence(unittest.TestCase):
    def test_aliases_and_graph_vs_rag(self):
        facts = {
            "F1": "Разработал RAG на Qdrant",
            "F2": "Использовал Postgres",
            "F3": "Настраивал K8s",
        }
        self.assertEqual(entities("Graph RAG / PostgreSQL"), {"GraphRAG", "PostgreSQL"})
        paths = evidence_paths(
            facts, ["PostgreSQL", "GraphRAG", "Kubernetes"], [["F1"], ["F1"], ["F2"]]
        )
        self.assertEqual(paths[0]["graph"], {"F2": ["PostgreSQL"]})
        self.assertIn("F2", paths[0]["fused"])
        self.assertEqual(paths[1]["graph"], {})
        self.assertEqual(paths[2]["graph"], {"F3": ["Kubernetes"]})

    def test_bilingual_practices_are_retrieval_candidates(self):
        facts = {
            "F1": "Руководил разработкой.",
            "F7": "Разработал чат с агентом.",
            "F16": "Проведение код‑ревью.",
            "F18": "Debugged production services.",
            "F19": "Написание тестов.",
        }
        queries = ["Do code reviews", "отладка", "Write tests", "Agile ceremonies", "product reviews"]
        paths = evidence_paths(facts, queries, [[] for _ in queries])
        self.assertEqual([p["fused"] for p in paths], [["F16"], ["F18"], ["F19"], [], []])
        self.assertEqual(entities("Ревью кода"), entities("CODE REVIEW"))
        self.assertEqual(entities("Unit testing"), entities("Модульное тестирование"))

    def test_graph_finds_adjacent_agent_experience_across_languages(self):
        facts = {"F1": "Разработал поиск по документам", "F2": "В учебном проекте использовал A2A"}
        path = evidence_paths(facts, ["operated multi-agent workflows in production"], [[]])[0]
        self.assertEqual(path["fused"], ["F2"])
        self.assertNotIn("A2A", entities("multi-agent workflows"))

    def test_eval_rejects_overclaim_and_wrong_evidence(self):
        from lab.vacancy_evals import grade

        result = grade(
            [
                {"index": 3, "status": "matched", "facts": ["F2"]},
                {"index": 1, "status": "matched", "facts": ["F3"]},
            ]
        )
        self.assertEqual(result["passed"], 0)

    def test_qualification_sections_prioritize_without_dropping_context(self):
        source = qualification_source(
            "Our team is proud of its craft.\n"
            "Core responsibilities and success metrics\n"
            "Deliver world-class work.\n"
            "Qualifications & experience\nRequired:\n"
            "Director experience in an agency.\n"
            "Experience leading a cross-functional team.\n"
            "Preferred:\nIndustry awards.\n"
            "Technical capabilities\nFigma and Sketch.\n"
            "Creative Competencies\nShow pride and passion.\nEnglish is required for interviews."
        )
        self.assertIn("craft", source)
        self.assertIn("world-class", source)
        self.assertIn("English is required for interviews.", source)
        self.assertLess(source.index("Figma"), source.index("world-class"))
        self.assertLess(source.index("Director experience"), source.index("Figma"))
        self.assertLess(source.index("Figma"), source.index("Industry awards"))
        self.assertEqual(qualification_source("Нужен Python."), "Нужен Python.")

    def test_design_claim_requires_evidence_beyond_implementation(self):
        state = {
            "language": "ru",
            "criteria": ["Проектирование HTTP API на FastAPI"],
            "facts": {
                "F1": "Разработал HTTP API на FastAPI.",
                "F2": "Спроектировал HTTP API на FastAPI.",
            },
        }
        for fact, expected in (("F1", "partial"), ("F2", "matched")):
            with self.subTest(fact=fact):
                draft = Draft(
                    matches=[Match(index=1, status="matched", facts=[fact], explanation="Разработка API")],
                    letter="Разрабатывал API.",
                    resume="Разрабатывал API.",
                )
                result = constrain_matches(state, draft)
                self.assertEqual(result.matches[0].status, expected)

    def test_keeps_explicit_required_tools_omitted_by_model(self):
        text = (
            "Ищем Backend-разработчика. Обязательно: проектирование API на FastAPI и работа с PostgreSQL. "
            "Опыт с Qdrant будет плюсом."
        )
        first = "Обязательно: проектирование API на FastAPI"
        picked = {first: Requirement(quote=first, priority="required", category="hard_skill")}
        added = preserve_explicit_skills(text, picked)
        self.assertEqual(list(added), ["работа с PostgreSQL."])
        self.assertEqual(added["работа с PostgreSQL."].priority, "required")

    def test_word_edit_uses_selected_source_when_match_has_multiple_facts(self):
        template = BytesIO()
        with ZipFile(template, "w") as archive:
            archive.writestr("[Content_Types].xml", "<Types/>")
            archive.writestr(
                DOCUMENT,
                f'<w:document xmlns:w="{WORD}"><w:body>'
                '<w:p><w:r><w:t>Создавал API</w:t></w:r></w:p>'
                '<w:p><w:r><w:t>Участвовал в интеграции</w:t></w:r></w:p>'
                '</w:body></w:document>',
            )
        report = {
            "facts": {"F1": "Создавал API", "F2": "[production] Участвовал в интеграции"},
            "draft": {"matches": [{
                "facts": ["F1", "F2"], "proposal_fact": "F2", "proposal": "Участвовал в интеграции сервисов",
            }]},
        }
        document, count = apply_edits(template.getvalue(), report)
        self.assertEqual(count, 1)
        with ZipFile(BytesIO(document)) as archive:
            xml = archive.read(DOCUMENT).decode()
        self.assertIn(">Создавал API<", xml)
        self.assertIn(">Участвовал в интеграции сервисов<", xml)

    def test_review_filters_confirmations_and_checks_document_references(self):
        draft = {
            "matches": [{"index": 1, "status": "gap"}, {"index": 2, "status": "matched"}],
            "resume": "Разрабатывал API",
            "letter": "Руководил международной\nкомандой",
        }
        review = Audit(
            issues=[
                ReviewIssue(issue_type="status_disagreement", index=1, expected_status="gap", comment="Опыт не указан"),
                ReviewIssue(issue_type="status_disagreement", index=2, expected_status="partial", comment="Подтверждена часть"),
                ReviewIssue(
                    issue_type="unsupported_claim",
                    field="letter", quote="Руководил международной командой", comment="Не подтверждено"
                ),
                ReviewIssue(issue_type="unsupported_claim", field="resume", quote="Управлял бюджетом", comment="Не подтверждено"),
            ],
        )
        issues, reference_errors, _ = review_findings(draft, review, {})
        self.assertEqual(len(issues), 2)
        self.assertIn("Требование 2 · частично", issues[0])
        self.assertIn("Письмо, «Руководил международной командой»", issues[1])
        self.assertEqual(len(reference_errors), 1)
        self.assertFalse(any("Требование 1" in item for item in issues))

    def test_supported_claim_remains_usable_for_partial_match(self):
        text = "Разработал HTTP API на FastAPI."
        draft = {
            "matches": [{"index": 1, "status": "partial"}],
            "resume": text,
            "letter": text,
        }
        review = Audit(
            issues=[
                ReviewIssue(
                    issue_type="confirmed_gap", field="letter", quote=text,
                    comment="Факт подтверждает разработку, но не проектирование.",
                ),
            ],
        )
        issues, reference_errors, notes = review_findings(draft, review, {})
        self.assertEqual((issues, reference_errors), ([], []))
        self.assertEqual(notes[0]["issue_type"], "confirmed_gap")

    def test_review_checks_explanation_even_when_match_status_is_correct(self):
        draft = {
            "matches": [
                {"index": 1, "status": "matched", "explanation": "Создал поиск по документам"},
                {"index": 2, "status": "partial", "explanation": "Добавил маршрутизацию запросов"},
            ],
            "resume": "Создал поиск по документам",
            "letter": "Создал поиск по документам",
        }
        review = Audit(
            issues=[
                ReviewIssue(
                    issue_type="unsupported_claim",
                    field="explanation", index=2, quote="маршрутизацию запросов",
                    comment="Факт подтверждает только поиск по документам",
                ),
                ReviewIssue(
                    issue_type="unsupported_claim",
                    field="explanation", index=1, quote="маршрутизацию запросов",
                    comment="Указан неверный критерий",
                ),
            ],
        )
        issues, reference_errors, _ = review_findings(draft, review, {})
        self.assertEqual(len(issues), 1)
        self.assertIn("Объяснение требования 2", issues[0])
        self.assertEqual(len(reference_errors), 1)
        self.assertIn("Объяснение требования 1", reference_errors[0])

    def test_mcp_reads_pinned_snapshot_and_filters_experience(self):
        lines = [
            "[learning] Песочница · Разработчик (2024) — Сделал A2A",
            "[production] Проект · Team Lead (2025) — Реализовал A2A",
        ]

        async def look_up(snapshot_id):
            async with evidence_session() as session:
                found = await session.call_tool(
                    "get_fact", {"snapshot_id": snapshot_id, "fact_id": "F1"}
                )
                search = await session.call_tool(
                    "search_facts",
                    {"snapshot_id": snapshot_id, "queries": ["A2A"], "experience": "production"},
                )
            self.assertFalse(found.isError, found.content)
            self.assertFalse(search.isError, search.content)
            return found.structuredContent, search.structuredContent["paths"]

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"LAB_DB": str(Path(tmp) / "facts.db")}
        ):
            with closing(storage.connect()) as db, db:
                vacancy_facts.init(db)
                original = vacancy_facts.snapshot(db, lines)
                reordered = vacancy_facts.snapshot(db, lines[::-1])
                self.assertEqual(original, vacancy_facts.snapshot(db, lines))
            fact, paths = asyncio.run(look_up(original))
            self.assertNotEqual(original, reordered)
            self.assertEqual(fact["stable_id"], vacancy_facts.load(reordered)["F2"]["stable_id"])
            self.assertEqual(fact["quote"], "Сделал A2A")
            self.assertEqual(fact["role"], "Разработчик")
            self.assertEqual(fact["period"], "2024")
            self.assertEqual(fact["experience"], "learning")
            self.assertEqual(paths[0]["fused"], ["F2"])

    def test_sources(self):
        self.assertEqual(
            telegram_message(
                json.dumps({"text": ["Нужен ", {"type": "bold", "text": "Python"}]})
            ),
            "Нужен Python",
        )
        self.assertEqual(rvc_link("https://app.rvc.global.example/jobs"), "")
        with self.assertRaises(ValueError):
            telegram_message('{"messages":[]}')

    def test_approval_and_reviewer_veto(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "LAB_DB": str(Path(tmp) / "lab.db"),
                    "ACTIVITY_DB": str(Path(tmp) / "events.db"),
                    "MODEL_API_KEY": "test",
                    "REVIEWER_MODEL": "test",
                    "WRITER_MODEL": "test",
                },
            ),
            TestClient(web.app) as c,
        ):
            self.assertEqual(c.get("/vacancies").status_code, 200)
            saved = c.post(
                "/vacancies/profile",
                data={"facts": "Базовый факт\nБазовый факт"},
                follow_redirects=False,
            )
            self.assertEqual(saved.status_code, 303)
            self.assertEqual(c.get("/vacancies").text.count("Базовый факт"), 2)
            self.assertEqual(
                c.post("/vacancies/profile", data={"facts": " "}).status_code, 422
            )
            response = c.post(
                "/vacancies/analyze", data={"mode": "demo"}, follow_redirects=False
            )
            self.assertEqual(response.status_code, 303, response.text)
            bench = c.post(
                "/vacancies/analyze", data={"mode": "demo", "benchmark": "true"}
            )
            self.assertIn("5 / 5", bench.text)
            self.assertIn("Уточняющий поиск", bench.text)
            path = response.headers["location"]
            result = c.get(path)
            self.assertIn("Требование → PostgreSQL → F3", result.text)
            self.assertIn("Предлагаемые изменения резюме", result.text)
            self.assertIn("Исходный опыт", result.text)
            trace = result.text.split("<summary>Этапы выполнения</summary>", 1)[1]
            trace = trace.split("</ol>", 1)[0]
            self.assertEqual(trace.count("Решение об уточняющем поиске"), 2)
            self.assertLess(trace.index("Извлечение требований"), trace.index("Ревью"))
            self.assertEqual(c.get(path + "/export/letter").status_code, 409)
            self.assertEqual(
                c.post(path + "/approve", follow_redirects=False).status_code, 303
            )
            self.assertIn("учебном", c.get(path + "/export/letter").text)

            async def judge(role, schema, instruction, data):
                if schema is Criteria:
                    return Criteria(
                        requirements=[Requirement(quote="Нужен GraphRAG", priority="required", category="hard_skill")],
                        language="ru",
                    )
                if schema is RetrievalGrades:
                    return RetrievalGrades(grades=[])
                if schema is QueryRewrite:
                    return QueryRewrite(queries=[])
                if schema is AtomicDraft:
                    return AtomicDraft(
                        matches=[
                            AtomicMatch(
                                index=1,
                                sub_checks=[SubCheck(check="GraphRAG", status="confirmed", fact_id="F8")],
                                explanation="Вымышленная ссылка",
                            )
                        ],
                        resume=(
                            "Проверенный текст GraphRAG" if "draft" in data
                            else "Эксперт по GraphRAG"
                        ),
                        letter="Владею GraphRAG",
                    )
                return Audit(
                    issues=[
                        ReviewIssue(
                            issue_type="status_disagreement", index=1, expected_status="gap",
                            comment="Графовый опыт не подтверждён",
                        ),
                        ReviewIssue(
                            issue_type="unsupported_claim", field="letter",
                            quote="Владею GraphRAG", comment="В фактах указан только RAG",
                        ),
                    ],
                    needs_resume_update=False,
                    resume_reason="Добавлять графовый опыт оснований нет.",
                )

            with patch("lab.vacancy_flow.ask", side_effect=judge):
                live = c.post(
                    "/vacancies/analyze",
                    data={
                        "mode": "live",
                        "text": "Нужен GraphRAG",
                        "facts": "Есть опыт RAG",
                    },
                    follow_redirects=False,
                )
            self.assertEqual(c.get("/vacancies").text.count("Базовый факт"), 2)
            bad = live.headers["location"]
            report = c.get(bad).text
            self.assertIn("GraphRAG · Нужно уточнить", report)
            self.assertIn("Обязательно", report)
            self.assertNotIn("Некорректная правка", report)
            self.assertIn("Проверки агента · 2", report)
            self.assertIn("Предварительная оценка адаптации резюме", report)
            self.assertIn("Письмо, «Владею GraphRAG»", report)
            self.assertEqual(c.post(bad + "/approve").status_code, 409)
