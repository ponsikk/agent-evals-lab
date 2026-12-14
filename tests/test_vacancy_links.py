import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage

from lab import vacancy_facts, web
from lab.vacancy_agentic_search import CriterionGrade, RetrievalGrades
from lab.vacancy_atoms import AtomicDraft, AtomicMatch, SubCheck
from lab.vacancy_flow import Criteria, Requirement
from lab.vacancy_review import Audit, ReviewIssue
from lab.vacancy_links import parse_posting, public_page, read_vacancy_link


class VacancyLinks(unittest.TestCase):
    def test_single_posting(self):
        data = {
            "@graph": [
                {
                    "@type": "JobPosting",
                    "title": "Engineer",
                    "description": "<p>Python</p><p>SQL</p>",
                }
            ]
        }
        html = '<script type="application/ld+json">' + json.dumps(data) + "</script>"
        self.assertEqual(parse_posting(html), ("Engineer", "Python\nSQL"))
        with self.assertRaises(ValueError):
            parse_posting(html + html)

    def test_rvc_stream_resolves_the_exact_record_and_byte_length(self):
        text = "<p>Разработка платформы</p>\n<p>FastAPI и React</p>"
        record = {
            "vacancy": {
                "maskedId": "sample-99",
                "position": "Tech Lead",
                "sourceDescription": "$ab",
            }
        }
        stream = f"ab:T{len(text.encode()):x},{text}12:{json.dumps(record)}\n"
        body = "<script>self.__next_f.push(" + json.dumps([1, stream]) + ")</script>"
        self.assertEqual(
            parse_posting(body, "sample-99"),
            ("Tech Lead", "Разработка платформы\nFastAPI и React"),
        )
        with self.assertRaises(ValueError):
            parse_posting(body, "other-99")

    def test_rvc_catalog_link_resolves_to_selected_posting(self):
        card = {"vacancy": {
            "maskedId": "team-lead-727513",
            "position": "Team Lead",
            "sourceDescription": "<p>Опыт руководства командой.</p>",
        }}
        body = "<script>self.__next_f.push(" + json.dumps([1, f"1:{json.dumps(card)}\n"]) + ")</script>"
        catalog = "https://app.rvc.global/jobs?view=all&salaryFloor=off&job=team-lead-727513"
        direct = "https://app.rvc.global/vacancy/view/team-lead-727513"
        with patch("lab.vacancy_links.public_page", new_callable=AsyncMock, return_value=body) as fetch:
            result = asyncio.run(read_vacancy_link(catalog, include_action=True))
            self.assertEqual(
                result, ("Team Lead", "Опыт руководства командой.", {"kind": "rvc", "url": direct})
            )
            self.assertEqual(fetch.await_args.args[1], direct)
            for url in (catalog + "&job=other", catalog.replace("team-lead-727513", "../other")):
                with self.assertRaisesRegex(ValueError, "не выбрана одна вакансия"):
                    asyncio.run(read_vacancy_link(url))
            self.assertEqual(fetch.await_count, 1)

    def test_private_address(self):
        with self.assertRaises(ValueError):
            asyncio.run(public_page(None, "https://127.0.0.1/job"))

    def test_telegram_post(self):
        with patch("lab.vacancy_links.public_page", new_callable=AsyncMock) as fetch:
            fetch.return_value = '<div class="tgme_widget_message_text js-message_text">Python<br>Remote</div>'
            self.assertEqual(
                asyncio.run(read_vacancy_link("https://t.me/channel/24")),
                ("Python", "Python\nRemote"),
            )
            self.assertEqual(
                fetch.await_args.args[1], "https://t.me/channel/24?embed=1"
            )

    def test_link_only_submission(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "LAB_DB": str(Path(tmp) / "db"),
                    "ACTIVITY_DB": str(Path(tmp) / "events"),
                    "MODEL_API_KEY": "test",
                    "REVIEWER_MODEL": "test",
                    "WRITER_MODEL": "test",
                },
            ),
            TestClient(web.app) as c,
            patch("lab.vacancies.read_vacancy_link", new_callable=AsyncMock) as fetch,
            patch("lab.vacancies.workflow.ainvoke", new_callable=AsyncMock) as run,
        ):
            data = {"source": "link", "mode": "live", "ref": "https://example.org/job"}
            self.assertIn(
                "Сохраните резюме один раз",
                c.post("/vacancies/analyze", data=data).text,
            )
            fetch.assert_not_awaited()
            c.post("/vacancies/profile", data={"facts": "Пишу на Python"})
            fetch.side_effect = ValueError("Карточка закрыта")
            failure = c.post("/vacancies/analyze", data=data)
            self.assertIn("Карточка закрыта", failure.text)
            self.assertIn(data["ref"], failure.text)
            run.assert_not_awaited()
            fetch.side_effect = None
            fetch.return_value = (
                "Инженер",
                "Нужен Python",
                {"kind": "telegram", "url": "https://t.me/recruiter"},
            )
            run.return_value = {
                "draft": {
                    "matches": [],
                    "resume": "Готовое резюме",
                    "letter": "Готовое письмо",
                },
                "facts": {},
                "issues": [],
            }
            result = c.post("/vacancies/analyze", data=data)
            self.assertIn("Готовое письмо", result.text)
            self.assertIn("Открыть Telegram", result.text)
            inputs = dict(run.await_args.args[0])
            version = inputs.pop("fact_snapshot")
            self.assertEqual(vacancy_facts.load(version)["F1"]["quote"], "Пишу на Python")
            self.assertEqual(
                inputs,
                {
                    "text": "Нужен Python",
                    "facts": {"F1": "Пишу на Python"},
                    "mode": "live",
                    "language": "auto",
                },
            )


    def test_rvc_activity_tracks_models_and_source_errors(self):
        title = "Инженер"
        quote = "Нужен Python"
        vacancy = {"vacancy": {
            "maskedId": "example-1", "position": title, "sourceDescription": quote,
        }}
        stream = "1:" + json.dumps(vacancy) + "\n"
        body = "<script>self.__next_f.push(" + json.dumps([1, stream]) + ")</script>"
        data = {
            "mode": "live",
            "source": "link",
            "watch": "true",
            "ref": "https://app.rvc.global/vacancy/view/example-1?tag=private-link-parameter",
        }
        draft = AtomicDraft(
            matches=[AtomicMatch(
                index=1, sub_checks=[SubCheck(check="Python", status="confirmed", fact_id="F1")],
                explanation="Python указан в профиле", proposal="Разрабатываю API на Python",
            )],
            resume="Разрабатываю API на Python",
            letter="Готов обсудить опыт разработки API.",
        )
        responses = [
            OutputParserException("Ответ первого запроса не разобран"),
            Criteria(requirements=[Requirement(quote=quote, priority="required", category="hard_skill")], language="ru"),
            RetrievalGrades(grades=[CriterionGrade(index=1, relevant_fact_ids=["F1"], sufficient=True)]),
            draft,
            Audit(
                issues=[ReviewIssue(issue_type="editorial_note", index=1, comment="Python подтверждён")],
                needs_resume_update=False,
                resume_reason="Достаточно письма",
            ),
        ]
        raw = AIMessage(content="", usage_metadata={"input_tokens": 15, "output_tokens": 3, "total_tokens": 18})
        mock_llm = Mock()
        mock_llm.with_structured_output.return_value.ainvoke = AsyncMock(side_effect=[
            {
                "raw": raw,
                "parsed": response if not isinstance(response, Exception) else None,
                "parsing_error": response if isinstance(response, Exception) else None,
            }
            for response in responses
        ])

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {
                "LAB_DB": str(Path(tmp) / "db"),
                "ACTIVITY_DB": str(Path(tmp) / "events"),
                "MODEL_API_KEY": "private-test-key",
                "WRITER_MODEL": "qwen/qwen-plus",
                "REVIEWER_MODEL": "test-reviewer",
            }),
            TestClient(web.app) as c,
            patch("lab.vacancy_links.public_page", new_callable=AsyncMock, return_value=body) as fetch,
            patch("lab.vacancy_flow.chat", return_value=mock_llm) as chat,
        ):
            c.post("/vacancies/profile", data={"facts": "Пишу на Python"})
            response = c.post("/vacancies/analyze", data=data, follow_redirects=False)
            self.assertEqual(response.status_code, 303, response.text)
            location = urlsplit(response.headers["location"])
            key = location.path.split("/")[-1]
            self.assertIn("private-link-parameter", location.fragment)
            self.assertIn("Проверка вакансии", c.get(location.path).text)
            events_url = f"/api/runs/{key}/events"
            log = c.get(events_url).text
            events = [json.loads(line[6:]) for line in log.splitlines() if line.startswith("data: ")]
            self.assertEqual(events[-1]["state"], "done")
            self.assertIn("Описание извлечено из публичного потока Next.js", log)
            self.assertIn("Ответ не прошёл проверку формата", log)
            self.assertIn("Расход токенов", log)
            self.assertIn('"входные_токены": 15', log)
            self.assertEqual(mock_llm.with_structured_output.return_value.ainvoke.await_count, 5)
            self.assertNotIn("Решение об уточняющем поиске", log)
            self.assertIn("MCP · search_facts", log)
            self.assertIn("Qdrant и граф вернули кандидатов", log)
            self.assertIn("test-reviewer", log)
            self.assertIn("Достаточно письма", log)
            self.assertNotIn("private-test-key", log)
            self.assertNotIn("private-link-parameter", log)
            self.assertNotIn("Пишу на Python", log)
            report = c.get(f"/vacancies/{key}").text
            self.assertIn("Открыть подробный журнал проверки", report)
            self.assertLess(
                report.index('<button type="submit">Скачать задачу для Codex</button>'),
                report.index("<details"),
            )
            self.assertIn("Добавить наблюдение для Codex", report)
            self.assertIn("Разбиение запросов", report)
            self.assertIn("Оценка релевантности выдачи", report)
            self.assertIn("Раунды поиска · 1", report)
            self.assertIn("Резюме менять не требуется", report)
            self.assertNotIn("Замечания к комплекту", report)
            task = c.post(
                f"/vacancies/{key}/improvement", data={"feedback": "Проверить покрытие навыков"}
            )
            self.assertEqual(task.status_code, 200)
            self.assertIn("Проверить покрытие навыков", task.text)
            self.assertIn("Требование 1: matched, факты: F1", task.text)
            self.assertIn("Токены по журналу: вход 75, выход 15", task.text)
            self.assertNotIn("Пишу на Python", task.text)

            chat.reset_mock()
            fetch.side_effect = ValueError("Источник вернул HTTP 403")
            response = c.post("/vacancies/analyze", data=data, follow_redirects=False)
            failed_key = urlsplit(response.headers["location"]).path.split("/")[-1]
            failed = c.get(f"/api/runs/{failed_key}/events").text
            self.assertIn('"state": "failed"', failed)
            self.assertIn("HTTP 403", failed)
            chat.assert_not_called()
