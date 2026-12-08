"""Regression from a saved vacancy report with fixed, synthetic evidence."""

import os
import tempfile
import unittest
from html import unescape
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from lab import activity, vacancies, web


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
