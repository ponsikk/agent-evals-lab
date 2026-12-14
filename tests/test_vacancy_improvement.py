"""Regression from a saved vacancy report with fixed, synthetic evidence."""

import asyncio
import os
import tempfile
import unittest
from html import unescape
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from lab import activity, vacancies, web
from lab.vacancy_atoms import AtomicDraft
from lab.vacancy_flow import atomic_results, revise
from lab.vacancy_improvement import diagnose
from lab.vacancy_review import Audit, review_findings


class VacancyImprovement(unittest.TestCase):
    def test_report_and_export_show_development_tasks_for_saved_run(self):
        blocks = [
            "Требование 2, «баз данных» → missing: Linux не упомянут. Оценка 'missing' верна.",
            "Требование 3, «Использовать coding agents» → missing: Факт описывает разработку чата.",
            "Требование 3, «Использовать coding agents» → missing: Чат не подтверждает применение инструмента.",
        ]
        report = {
            "id": "diagnosis-fixture", "title": "Team Lead", "mode": "live", "language": "ru",
            "issues": blocks,
            "criteria": ["Руководство", "Базы данных и Linux", "Использовать coding agents"],
            "facts": {"F1": "Синтетическая исходная строка", "F2": "Разработал чат с AI-агентом."},
            "draft": {"resume": "Учебный профиль", "letter": "Учебное письмо", "matches": [
                {"index": 1, "status": "matched", "facts": ["F2"], "explanation": "",
                 "proposal": "Руководил разработкой", "proposal_fact": "F1"},
                {"index": 2, "status": "partial", "facts": ["F2"], "explanation": "", "sub_checks": [
                    {"check": "баз данных", "status": "confirmed", "fact_id": "F2"},
                    {"check": "Linux", "status": "missing", "fact_id": None},
                ]},
                {"index": 3, "status": "matched", "facts": ["F2"], "explanation": "", "sub_checks": [
                    {"check": "Использовать coding agents", "status": "confirmed", "fact_id": "F2"},
                ]},
            ]},
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {
                "LAB_DB": str(Path(directory) / "reports.db"),
                "ACTIVITY_DB": str(Path(directory) / "events.db"),
            }),
            TestClient(web.app) as client,
        ):
            vacancies.persist_report(report)
            page = client.get("/vacancies/diagnosis-fixture")
            prompt_path = "/vacancies/diagnosis-fixture/improvement"
            preview = client.get(prompt_path)
            with_feedback = client.post(prompt_path, data={"action": "preview", "feedback": "Перепроверить"})
            exported = client.post(prompt_path, data={"feedback": "Перепроверить"})
        self.assertEqual(page.status_code, 200)
        self.assertIn("Открыть промпт для Codex", page.text)
        self.assertEqual(preview.status_code, 200)
        self.assertIn("Скопировать промпт", preview.text)
        self.assertIn("Промпт для Codex", preview.text)
        self.assertEqual(with_feedback.status_code, 200)
        self.assertEqual(exported.status_code, 200)
        self.assertIn(exported.text, unescape(with_feedback.text))
        for output in (page.text, exported.text):
            self.assertIn("Доработки агента для Codex", output)
            self.assertIn("Правка ссылается на F1, подтверждение опирается на F2", output)
            self.assertIn("замечание к «баз данных» называет «Linux»", output)
            self.assertIn("«Использовать coding agents» подтверждено по F2", output)
            self.assertIn("Повторные замечания об одном изменении статуса", output)
            self.assertIn("Регрессионная проверка", output)
        self.assertIn("Перепроверить", exported.text)
        self.assertNotIn("Синтетическая исходная строка", exported.text)
        self.assertIn("Экспорт откроется после успешного ревью", page.text)


    def test_unchanged_revision_explains_open_atomic_transition(self):
        state = {
            "id": "revision-fixture", "title": "Учебная вакансия", "mode": "live", "language": "ru",
            "criteria": ["Разработка backend и production"], "criterion_sub_checks": [["backend", "production"]],
            "facts": {"F1": "Разрабатывал API для тестового сервиса."}, "ranked": [["F1"]],
        }
        unchanged = AtomicDraft(
            resume="Учебный профиль", letter="Учебное письмо",
            matches=[{"index": 1, "explanation": "", "sub_checks": [
                {"check": "backend", "status": "confirmed", "fact_id": "F1"},
                {"check": "production", "status": "needs_clarification"},
            ]}],
        )
        previous = atomic_results(state, unchanged).model_dump()
        review = Audit(issues=[{
            "issue_type": "status_disagreement", "index": 1, "atom_index": 2,
            "expected_atom_status": "missing", "comment": "Эксплуатация в production не подтверждена.",
        }])
        issues, errors, _ = review_findings(previous, review, state["facts"])
        state.update(draft=previous, issues=issues, review_reference_errors=errors)
        with patch("lab.vacancy_flow.ask", new=AsyncMock(return_value=unchanged)):
            stopped = asyncio.run(revise(state))
        self.assertTrue(stopped["revision_stopped"])
        report = {**state, **stopped}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {
                "LAB_DB": str(Path(directory) / "reports.db"),
                "ACTIVITY_DB": str(Path(directory) / "events.db"),
            }),
            TestClient(web.app) as client,
        ):
            vacancies.persist_report(report)
            page = client.get("/vacancies/revision-fixture")
            exported = client.post("/vacancies/revision-fixture/improvement")
        for output in (page, exported):
            self.assertEqual(output.status_code, 200)
            self.assertIn("Автор вернул тот же черновик", output.text)
            self.assertIn("Требование 1 · «production»", output.text)
            self.assertIn("needs_clarification → missing", output.text)
        self.assertEqual(diagnose({**report, "revision_stopped": False}), [])
        corrected = previous["matches"][0]["sub_checks"][1]
        corrected["status"] = "missing"
        self.assertEqual(diagnose(report), [])

    def test_mixed_stack_diagnosis_explains_missing_checks_without_review_findings(self):
        quote = "Опыт работы с реляционными базами данных, Redis, Docker и AWS, Azure или GCP."
        match = {
            "index": 1, "status": "gap", "facts": [], "explanation": "",
            "sub_checks": [{"check": quote, "status": "needs_clarification", "fact_id": None}],
        }
        report = {
            "id": "mixed-stack", "title": "Учебная вакансия", "mode": "live", "language": "ru",
            "issues": [], "criteria": [quote], "facts": {},
            "draft": {"resume": "Учебный профиль", "letter": "Учебное письмо", "matches": [match]},
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {
                "LAB_DB": str(Path(directory) / "reports.db"),
                "ACTIVITY_DB": str(Path(directory) / "events.db"),
            }),
            TestClient(web.app) as client,
        ):
            vacancies.persist_report(report)
            page = client.get("/vacancies/mixed-stack")
            exported = client.post("/vacancies/mixed-stack/improvement")
        for output in (page, exported):
            self.assertEqual(output.status_code, 200)
            self.assertIn("Требование 1 сохранено одним атомом", output.text)
            self.assertIn("«реляционными базами данных», «Redis», «Docker»", output.text)
            self.assertIn("«AWS, Azure или GCP» одним атомом", output.text)
            self.assertIn("частичное совпадение", output.text)

        match["sub_checks"] = [{"check": skill} for skill in ("Redis", "Docker", "AWS, Azure или GCP")]
        self.assertEqual(diagnose(report), [])
        for alternative in (
            "Опыт работы с AWS, Azure или GCP.",
            "Docker или Kubernetes и AWS или GCP.",
            "Docker и AWS или GCP.",
        ):
            with self.subTest(alternative=alternative):
                match["sub_checks"] = [{"check": alternative}]
                self.assertEqual(diagnose({**report, "criteria": [alternative]}), [])

    def test_clean_run_always_exports_prompt_with_optional_observation(self):
        report = {
            "id": "clean-export", "title": "Учебная вакансия", "mode": "live", "language": "ru",
            "review_history": [["В первом объяснении клиентскую разработку приняли за серверную."], []],
            "issues": [], "criteria": ["Python"], "facts": {"F1": "Разработал тестовый сервис на Python."},
            "draft": {"resume": "Учебный профиль", "letter": "Учебное письмо", "matches": [
                {"index": 1, "status": "matched", "facts": ["F1"], "explanation": ""},
            ]},
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {
                "LAB_DB": str(Path(directory) / "reports.db"),
                "ACTIVITY_DB": str(Path(directory) / "events.db"),
            }),
            TestClient(web.app) as client,
        ):
            vacancies.persist_report(report)
            path = "/vacancies/clean-export/improvement"
            report_page = client.get("/vacancies/clean-export")
            preview = client.get(path)
            diagnostics = client.post(path, data={"feedback": "   "})
            task = client.post(path, data={"feedback": "Проверить оценку требования 1."})
        self.assertIn("Скачать задачу для Codex", report_page.text)
        for output in (preview, diagnostics):
            self.assertEqual(output.status_code, 200)
            self.assertIn("Проверь качество и расход токенов", output.text)
            self.assertIn("Требование 1: matched, факты: F1", output.text)
            self.assertIn("Замечания до доработки", output.text)
            self.assertIn("В первом объяснении клиентскую разработку приняли за серверную.", output.text)
            self.assertIn("Открытых замечаний нет.", output.text)
            self.assertNotIn("Доработай агента вакансий", output.text)
        self.assertTrue(diagnostics.text.startswith("# Задача для Codex"))
        self.assertTrue(task.text.startswith("# Задача для Codex"))
        self.assertIn("Доработай агента вакансий", task.text)
        self.assertIn("Проверить оценку требования 1.", task.text)

    def test_search_retry_task_uses_cost_and_evidence_per_requirement(self):
        base = {
            "title": "Учебная вакансия", "mode": "live", "language": "ru",
            "issues": [], "criteria": ["Python", "Поддержка"], "search_attempts": 2,
            "facts": {"F1": "Разрабатывал тестовый сервис.", "F2": "Поддерживал сервис."},
        }
        first = [["F1"], []]
        for key, second, second_match_facts, expected_task in (
            ("unused-retry", [["F1"], ["F1"]], [], True),
            ("used-from-other-criterion", [["F1"], []], ["F1"], True),
            ("new-link", [["F1"], ["F1"]], ["F1"], False),
            ("new-fact", [["F1", "F2"], []], ["F2"], False),
        ):
            with self.subTest(key=key):
                report = {**base, "id": key, "draft": {
                    "resume": "Учебный профиль", "letter": "Учебное письмо", "matches": [
                        {"index": 1, "status": "matched", "facts": ["F1"], "explanation": ""},
                        {"index": 2, "status": "matched" if second_match_facts else "gap",
                         "facts": second_match_facts, "explanation": ""},
                    ],
                }}
                with (
                    tempfile.TemporaryDirectory() as directory,
                    patch.dict(os.environ, {
                        "LAB_DB": str(Path(directory) / "reports.db"),
                        "ACTIVITY_DB": str(Path(directory) / "events.db"),
                    }),
                    TestClient(web.app) as client,
                ):
                    vacancies.persist_report(report)
                    activity.begin(key, "Учебная вакансия", kind="vacancy")
                    activity.emit(key, "Python", "Проверена релевантность выдачи",
                                  details={"раунд": 1, "факты_по_требованиям": first})
                    for schema, count in (("QueryRewrite", 1000), ("RetrievalGrades", 240)):
                        activity.emit(key, "Модель", "Запрашиваем модель", details={"схема": schema})
                        activity.emit(key, "Модель", "Расход токенов", details={"входные_токены": count})
                    activity.emit(key, "Python", "Проверена релевантность выдачи",
                                  details={"раунд": 2, "факты_по_требованиям": second})
                    activity.emit(key, "Модель", "Запрашиваем модель", details={"схема": "AtomicDraft"})
                    activity.emit(key, "Модель", "Расход токенов", details={"входные_токены": 9999})
                    page = client.get(f"/vacancies/{key}")
                    prompt = client.post(f"/vacancies/{key}/improvement")
                for output in (page, prompt):
                    self.assertEqual(output.status_code, 200)
                    if not expected_task:
                        self.assertNotIn("Повторный поиск без новых использованных доказательств", output.text)
                    else:
                        self.assertIn("Повторный поиск без новых использованных доказательств", output.text)
                        self.assertIn("1 240 токенов", output.text)

    def test_failed_journal_has_a_prompt_without_a_saved_report(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {
                "LAB_DB": str(Path(directory) / "reports.db"),
                "ACTIVITY_DB": str(Path(directory) / "events.db"),
            }),
            TestClient(web.app) as client,
        ):
            activity.begin("failed-review", "Вакансия", kind="vacancy")
            activity.emit("failed-review", "LangChain", "Запрашиваем модель", details={"схема": "Audit"})
            activity.emit("failed-review", "LangChain", "Расход токенов", details={"выходные_токены": 65536})
            activity.emit("failed-review", "LangGraph", "Ревью · ошибка", details={"тип": "AttributeError"})
            activity.emit("failed-review", "Стенд", "Проверка завершилась ошибкой.", "failed")
            journal = client.get("/vacancies/activity/failed-review")
            preview = client.get("/vacancies/failed-review/improvement")
            exported = client.post("/vacancies/failed-review/improvement")
        self.assertEqual(journal.status_code, 200)
        self.assertIn("Открыть промпт для Codex", journal.text)
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(exported.status_code, 200)
        for output in (preview.text, exported.text):
            self.assertIn("Ревью · ошибка", output)
            self.assertIn("AttributeError", output)
            self.assertIn("выход 65536", output)


if __name__ == "__main__":
    unittest.main()
