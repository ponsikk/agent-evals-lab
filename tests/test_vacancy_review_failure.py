"""Recover a drafted vacancy when the reviewer returns no tool result."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import urlsplit

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from openai import PermissionDeniedError, RateLimitError

from lab import web
from lab.vacancy_agentic_search import CriterionGrade, RetrievalGrades
from lab.vacancy_atoms import AtomicDraft, AtomicMatch, SubCheck
from lab.vacancy_flow import Criteria, Requirement, structured_reply
from lab.vacancy_review import Audit


class EmptyReview(unittest.IsolatedAsyncioTestCase):
    async def test_empty_structured_reply_retries_instead_of_returning_none(self):
        parsed = Audit(issues=[])
        model = Mock()
        model.with_structured_output.return_value.ainvoke = AsyncMock(side_effect=[
            {"raw": AIMessage(content=""), "parsed": None, "parsing_error": None},
            {"raw": AIMessage(content=""), "parsed": parsed, "parsing_error": None},
        ])
        with patch("lab.vacancy_flow.chat", return_value=model):
            actual = await structured_reply("REVIEWER", Audit, [("system", "Проверь")])
        self.assertEqual(actual, parsed)
        self.assertEqual(model.with_structured_output.return_value.ainvoke.await_count, 2)


class DeferredReview(unittest.TestCase):
    def test_truncated_review_preserves_draft_and_allows_resume_from_audit(self):
        truncated = AIMessage(
            content="private-model-output",
            response_metadata={"finish_reason": "length"},
            usage_metadata={"input_tokens": 50, "output_tokens": 4096, "total_tokens": 4146},
        )
        self.check_recovery(
            {"raw": truncated, "parsed": None, "parsing_error": None},
            expected="Ответ Audit усечён", trace_field='"завершение": "length"',
            evidence=("length", "4 096"),
        )

    def test_access_denied_at_criteria_is_visible_without_retry_or_private_response(self):
        error = PermissionDeniedError(
            "private-model-output", response=httpx.Response(403, request=httpx.Request("POST", "https://example.com")),
            body={"error": "Access denied by security policy.", "raw": "private-transport-data"},
        )
        model = Mock()
        invoke = AsyncMock(side_effect=error)
        model.with_structured_output.return_value.ainvoke = invoke
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {
                "LAB_DB": str(Path(directory) / "reports.db"), "ACTIVITY_DB": str(Path(directory) / "events.db"),
                "MODEL_API_KEY": "mock-key", "WRITER_MODEL": "qwen/qwen-plus",
                "REVIEWER_MODEL": "reviewer", "SECOND_REVIEWER_MODEL": "backup",
            }),
            TestClient(web.app) as client,
            patch("lab.vacancies.read_vacancy_link", new=AsyncMock(return_value=("Engineer", "Нужен Python", None))),
            patch("lab.vacancy_flow.chat", return_value=model),
        ):
            client.post("/vacancies/profile", data={"facts": "Разрабатывал на Python"})
            started = client.post("/vacancies/analyze", data={
                "mode": "live", "source": "link", "watch": "true", "ref": "https://example.com/job",
            }, follow_redirects=False)
            key = urlsplit(started.headers["location"]).path.rsplit("/", 1)[-1]
            trace = client.get(f"/api/runs/{key}/events").text
            prompt = client.get(f"/vacancies/{key}/improvement").text
            self.assertIn('"state": "failed"', trace)
            invoke.assert_awaited_once()
            for output in (trace, prompt):
                for term in ("HTTP 403", "Политика безопасности", "Criteria", "qwen/qwen-plus"):
                    self.assertIn(term, output)
                for secret in ("mock-key", "private-transport-data", "private-model-output"):
                    self.assertNotIn(secret, output)

    def test_budget_denial_preserves_draft(self):
        self.check_recovery(
            PermissionDeniedError(
                "private-model-output", response=httpx.Response(403, request=httpx.Request("POST", "https://example.com")),
                body={"error": {"metadata": {"limit_source": "openrouter_key_limit", "raw": "private-transport-data"}}},
            ),
            expected="Отказ в доступе к модели", trace_field='"HTTP": 403',
            evidence=("Audit", "HTTP 403", "лимит расходов"),
        )

    def test_rate_limit_diagnosis_and_manual_retry(self):
        response = httpx.Response(
            429, request=httpx.Request("POST", "https://example.com/chat/completions"),
            headers={"Retry-After": "8", "X-Private-Header": "private-transport-data"},
        )
        rate_limit = RateLimitError(
            "private-model-output", response=response,
            body={"error": {"metadata": {
                "limit_source": "upstream_provider_shared_pool", "raw": "private-transport-data",
            }}},
        )
        self.check_recovery(
            rate_limit, expected="Ограничение частоты запросов",
            trace_field='"HTTP": 429',
            evidence=("Audit", "upstage/solar-mini-4-5", "HTTP 429", "upstream_provider_shared_pool", "Retry-After: 8 с"),
        )

    def check_recovery(self, failed_reply, *, expected, trace_field, evidence):
        quote = "Нужен Python"
        prepared = AtomicDraft(
            matches=[AtomicMatch(
                index=1, sub_checks=[SubCheck(check="Python", status="confirmed", fact_id="F1")],
                explanation="Опыт подтверждён",
            )],
            resume="Разрабатывал на Python", letter="Могу рассказать о разработке на Python.",
        )
        plain = AIMessage(content="")
        outputs = [
            (plain, Criteria(requirements=[Requirement(
                quote=quote, priority="required", category="hard_skill",
            )], language="ru")),
            (plain, RetrievalGrades(grades=[CriterionGrade(index=1, relevant_fact_ids=["F1"], sufficient=True)])),
            (plain, prepared),
            (plain, Audit(issues=[])),
        ]
        model = Mock()
        replies = [
            {"raw": raw, "parsed": parsed, "parsing_error": None}
            for raw, parsed in outputs
        ]
        replies.insert(3, failed_reply)
        model.with_structured_output.return_value.ainvoke = AsyncMock(side_effect=replies)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(os.environ, {
                "LAB_DB": str(Path(directory) / "reports.db"),
                "ACTIVITY_DB": str(Path(directory) / "events.db"),
                "MODEL_API_KEY": "mock-key",
                "WRITER_MODEL": "qwen/qwen-plus",
                "REVIEWER_MODEL": "upstage/solar-mini-4-5",
            }),
            TestClient(web.app) as client,
            patch("lab.vacancies.read_vacancy_link", new=AsyncMock(return_value=("Engineer", quote, None))),
            patch("lab.vacancy_flow.call_search", new=AsyncMock(return_value=[
                {"fused": ["F1"], "vector": ["F1"], "graph": {}},
            ])) as search,
            patch("lab.vacancy_flow.chat", return_value=model) as chat,
        ):
            client.post("/vacancies/profile", data={"facts": "Разрабатывал на Python"})
            started = client.post("/vacancies/analyze", data={
                "mode": "live", "source": "link", "watch": "true", "ref": "https://example.com/job",
            }, follow_redirects=False)
            key = urlsplit(started.headers["location"]).path.rsplit("/", 1)[-1]
            path = f"/vacancies/{key}"
            report = client.get(path)
            self.assertEqual(report.status_code, 200)
            self.assertIn("Ревью не завершилось. Черновик сохранён.", report.text)
            self.assertIn(prepared.letter, report.text)
            self.assertEqual(client.post(path + "/approve").status_code, 409)
            prompt = client.post(path + "/improvement").text
            for output in (report.text, prompt):
                self.assertIn(expected, output)
                for detail in evidence:
                    self.assertIn(detail, output)
                self.assertNotIn("private-transport-data", output)
            trace = client.get(f"/api/runs/{key}/events").text
            self.assertIn('"state": "done"', trace)
            self.assertIn(trace_field, trace)
            self.assertNotIn("private-transport-data", trace)
            self.assertNotIn("private-model-output", trace)
            self.assertEqual(chat.call_args_list[1].kwargs["max_tokens"], 1536)
            self.assertEqual(chat.call_args_list[3].kwargs["max_tokens"], 4096)

            resumed = client.post(path + "/revise", follow_redirects=False)
            self.assertEqual(resumed.status_code, 303)
            reviewed = resumed.headers["location"]
            reviewed_page = client.get(reviewed).text
            self.assertNotIn("Ревью не завершилось", reviewed_page)
            self.assertIn("Открыть подробный журнал проверки", reviewed_page)
            reviewed_key = reviewed.rsplit("/", 1)[-1]
            retry_trace = client.get(f"/api/runs/{reviewed_key}/events").text
            self.assertIn('"схема": "Audit"', retry_trace)
            self.assertNotIn("AtomicDraft", retry_trace)
            self.assertEqual(client.post(reviewed + "/approve", follow_redirects=False).status_code, 303)
            search.assert_awaited_once()
            self.assertEqual(model.with_structured_output.return_value.ainvoke.await_count, 5)


if __name__ == "__main__":
    unittest.main()
