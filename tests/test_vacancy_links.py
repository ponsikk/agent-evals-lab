import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from lab import web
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
            fetch.return_value = ("Инженер", "Нужен Python")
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
            self.assertEqual(
                run.await_args.args[0],
                {
                    "text": "Нужен Python",
                    "facts": {"F1": "Пишу на Python"},
                    "mode": "live",
                    "language": "auto",
                },
            )
