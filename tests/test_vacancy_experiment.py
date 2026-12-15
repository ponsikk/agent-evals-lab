"""Exercise the paid-series entry point with local, metered model responses."""

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from openai import APIConnectionError

from lab import activity, vacancies, vacancy_experiment, vacancy_flow, web
from lab.vacancy_agentic_search import CriterionGrade, RetrievalGrades
from lab.vacancy_atoms import AtomicDraft, AtomicMatch, SubCheck
from lab.vacancy_experiment import CHANGES, Comparison, EvidenceReview, Proposal, regression
from lab.vacancy_review import Audit


def reply(result, tokens=20):
    raw = AIMessage(content="", usage_metadata={
        "input_tokens": tokens - 2, "output_tokens": 2, "total_tokens": tokens,
    } if tokens else None)
    return {"raw": raw, "parsed": result, "parsing_error": None}


def attempt(choice, usefulness="same", *, proof=True):
    return [
        reply(Proposal(choice=choice, reason="Проверить точность формулировок.")),
        reply(RetrievalGrades(grades=[
            CriterionGrade(index=1, relevant_fact_ids=["F1"], sufficient=True)
        ])),
        reply(AtomicDraft(
            matches=[AtomicMatch(
                index=1, sub_checks=[SubCheck(check="Python", status="confirmed", fact_id="F1")],
                explanation="Подтверждено",
            )],
            resume="Разрабатываю на Python", letter=f"Опыт Python · {choice}",
        )),
        reply(Audit(issues=[])),
        reply(Comparison(
            grounded=proof, preserves_evidence=True, usefulness=usefulness, reason="Сравнение завершено."
        )),
    ]


class VacancyExperiment(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {
            "LAB_DB": str(Path(tmp) / "reports.db"), "ACTIVITY_DB": str(Path(tmp) / "events.db"),
            "MODEL_API_KEY": "mock", "WRITER_MODEL": "writer", "REVIEWER_MODEL": "reviewer",
        }))
        self.client = self.enterContext(TestClient(web.app))
        self.model = Mock()
        self.invoke = AsyncMock()
        self.model.with_structured_output.return_value.ainvoke = self.invoke
        self.enterContext(patch("lab.vacancy_flow.chat", return_value=self.model))
        self.search = self.enterContext(patch(
            "lab.vacancy_flow.call_search", new_callable=AsyncMock,
            return_value=[{"vector": ["F1"], "graph": {}, "fused": ["F1"]}],
        ))
        self.base = {
            "id": "base", "mode": "live", "language": "ru", "title": "Инженер",
            "text": "Нужен Python", "criteria": ["Python"], "criterion_sub_checks": [["Python"]],
            "facts": {"F1": "Разрабатываю на Python"}, "fact_snapshot": "fixed", "ranked": [["F1"]],
            "draft": {"matches": [{
                "index": 1, "status": "matched", "facts": ["F1"], "explanation": "",
                "sub_checks": [{"check": "Python", "status": "confirmed", "fact_id": "F1"}],
            }], "resume": "Был опыт Python", "letter": "Добрый день"},
            "issues": [],
        }
        vacancies.persist_report(self.base)
        activity.begin("base", "Инженер", kind="vacancy")
        for schema, count in (("Criteria", 900), ("AtomicDraft", 100)):
            activity.emit("base", "Модель", "Запрашиваем модель", details={"схема": schema})
            activity.emit("base", "Модель", "Расход токенов", details={
                "входные_токены": count - 5, "выходные_токены": 5,
            })
        activity.emit("base", "Стенд", "Готово", "done")

    def series(self, **options):
        response = self.client.post("/vacancies/base/experiment", data=options, follow_redirects=False)
        self.assertEqual(response.status_code, 303, response.text)
        key = response.headers["location"].split("/")[-1]
        self.assertEqual(activity.status(key), "done")
        self.assertFalse(vacancies.active_series)
        return vacancies.get(key)

    def test_reuses_graph_and_stops_after_three_rejections(self):
        self.invoke.side_effect = [
            *attempt("brief_reasons"),
            *attempt("letter", "better", proof=False),
            *attempt("priorities", "worse"),
            *attempt("experience"),
        ]
        self.assertIn("Запустить серию", self.client.get("/vacancies/base").text)
        result = self.series()
        summary = result["experiment"]
        self.assertEqual(summary["best_round"], 1, summary)
        self.assertEqual(summary["baseline_tokens"], 100)
        self.assertEqual(summary["best_tokens"], 60)
        self.assertEqual(summary["used"], 400)
        self.assertEqual(summary["changes"], ["brief_reasons"])
        self.assertIn("Три попытки", summary["stop"])
        self.assertEqual(self.search.await_count, 4)
        self.assertEqual(self.search.await_args.args[0], "fixed")
        self.assertEqual(vacancies.get("base")["draft"], self.base["draft"])
        self.assertIn("Объясни каждый атом", self.invoke.await_args_list[2].args[0][0][1])
        self.assertNotIn(CHANGES["letter"], self.invoke.await_args_list[12].args[0][0][1])
        path = "/vacancies/" + result["id"]
        self.assertIn("Итоговый промпт", self.client.get(path).text)
        prompt = self.client.post(path + "/improvement").text
        self.assertIn("100 → 60", prompt)
        self.assertIn("отклонено", prompt)
        self.assertIn("brief_reasons", prompt)
        self.assertNotIn("Разрабатываю на Python", prompt)
        self.assertEqual(self.client.get(path + "/export/letter").status_code, 409)

    def test_ten_trials_and_limits(self):
        for limit in (0, 11):
            response = self.client.post("/vacancies/base/experiment", data={"trials": limit})
            self.assertEqual(response.status_code, 422)
        self.invoke.side_effect = [
            response for choice in CHANGES if choice != "single_search"
            for response in attempt(choice, "better")
        ]
        result = self.series(trials=10)
        self.assertEqual(len(result["experiment"]["trials"]), 10, result["experiment"])
        self.assertEqual(self.invoke.await_count, 50)
        audit = self.invoke.await_args_list[3].args[0][1][1]
        self.assertNotIn('"proposal_fact": ""', audit)
        self.assertIn('"fact_id": "F1"', audit)

    def test_stop_on_budget_or_unknown_usage(self):
        self.invoke.side_effect = attempt("letter")
        result = self.series(budget=40)
        self.assertEqual(self.invoke.await_count, 2)
        self.assertIn("порог", result["experiment"]["stop"])
        self.assertEqual(result["draft"], self.base["draft"])
        self.invoke.side_effect = [reply(Proposal(choice="role", reason="Проверка"), tokens=None)]
        result = self.series()
        self.assertTrue(result["experiment"]["incomplete"])
        self.assertEqual(self.invoke.await_count, 3)

    def test_single_active_series_and_stop_during_model_call(self):
        async def exercise():
            started = asyncio.Event()
            release = asyncio.Event()

            async def answer(messages):
                started.set()
                await release.wait()
                return reply(Proposal(choice="role", reason="Сверка ролей"))

            self.invoke.side_effect = answer
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=web.app), base_url="http://test") as client:
                first = asyncio.create_task(client.post("/vacancies/base/experiment"))
                try:
                    await asyncio.wait_for(started.wait(), timeout=5)
                    duplicate = await asyncio.wait_for(client.post("/vacancies/base/experiment"), timeout=5)
                    key = duplicate.headers["location"].split("/")[-1]
                    self.assertIn("Остановить серию", (await client.get(duplicate.headers["location"])).text)
                    self.assertEqual((await client.post(f"/vacancies/{key}/stop")).status_code, 303)
                finally:
                    release.set()
                    initial = await first
                self.assertEqual(initial.headers["location"], duplicate.headers["location"])
                self.assertEqual(self.invoke.await_count, 1)
                self.assertIn("пользователем", vacancies.get(key)["experiment"]["stop"])

        asyncio.run(exercise())

    def test_error_keeps_the_last_accepted_version(self):
        self.invoke.side_effect = [*attempt("letter"), RuntimeError("mock failure")]
        result = self.series()
        self.assertEqual(result["experiment"]["best_round"], 1)
        self.assertIn("RuntimeError", result["experiment"]["stop"])
        self.assertIn("letter", result["draft"]["letter"])

    def test_connection_retry_only_repeats_the_failed_request(self):
        disconnected = APIConnectionError(request=httpx.Request("POST", "https://example.test/"))
        self.invoke.side_effect = [disconnected, *attempt("role")]
        with patch("lab.vacancy_flow.CONNECTION_RETRY_DELAYS", (0, 0)):
            result = self.series(trials=1)
        summary = result["experiment"]
        self.assertEqual(summary["best_round"], 1, summary)
        self.assertEqual(summary["used"], 100)
        self.assertTrue(summary["incomplete"])
        self.assertEqual(self.invoke.await_args_list[0], self.invoke.await_args_list[1])
        self.assertEqual(self.search.await_count, 1)
        self.assertEqual(self.invoke.await_count, 6)

    def test_retry_during_analysis_cannot_claim_token_savings(self):
        replies = attempt("letter")
        replies.insert(2, APIConnectionError(request=httpx.Request("POST", "https://example.test/")))
        self.invoke.side_effect = replies
        with patch("lab.vacancy_flow.CONNECTION_RETRY_DELAYS", (0, 0)):
            result = self.series(trials=1)
        summary = result["experiment"]
        self.assertEqual(summary["best_round"], 0)
        self.assertIsNone(summary["trials"][0]["tokens"])
        self.assertTrue(summary["incomplete"])

    def test_interruption_and_resume_from_legacy_report(self):
        failures = [APIConnectionError(request=httpx.Request("POST", "https://example.test/")) for _ in range(3)]
        self.invoke.side_effect = [*attempt("role"), *attempt("letter"), *failures]
        with patch("lab.vacancy_flow.CONNECTION_RETRY_DELAYS", (0, 0)):
            result = self.series(budget=500)
        summary = result["experiment"]
        self.assertEqual(summary["interruption"], "connection")
        self.assertEqual(summary["used"], 200)
        self.assertEqual(summary["best_round"], 1)
        events = vacancies.load_run_events(result["id"])
        self.assertEqual(sum(e["message"] == summary["stop"] for e in events), 1)
        self.assertEqual(sum("повтор запроса" in e["message"] for e in events), 2)
        self.assertIn("Продолжить с попытки 3", self.client.get("/vacancies/" + result["id"]).text)

        del summary["interruption"]
        summary["stop"] = "Серия прервана из-за ошибки OpenAIConnectionError."
        vacancies.persist_report({**result, "id": "old"})
        self.assertIn("Продолжить с попытки 3", self.client.get("/vacancies/old").text)
        self.invoke.reset_mock()
        self.invoke.side_effect = [*attempt("experience"), *attempt("priorities")]
        response = self.client.post("/vacancies/old/experiment", data={
            "resume": "true", "trials": 1, "budget": 100000,
        }, follow_redirects=False)
        self.assertEqual(response.status_code, 303)
        key = response.headers["location"].split("/")[-1]
        resumed = vacancies.get(key)
        updated = resumed["experiment"]
        self.assertEqual(updated["limit"], 10)
        self.assertEqual(updated["budget"], 500)
        self.assertEqual(updated["used"], 400)
        self.assertTrue(updated["incomplete"])
        self.assertEqual(updated["best_round"], 1)
        self.assertEqual(updated["trials"][:2], summary["trials"])
        self.assertEqual([t["number"] for t in updated["trials"]], [1, 2, 3, 4])
        self.assertIn("Три попытки", updated["stop"])
        self.assertEqual(resumed["draft"], result["draft"])
        proposal = json.loads(self.invoke.await_args_list[0].args[0][1][1])
        self.assertNotIn("role", proposal["available"])
        self.assertNotIn("letter", proposal["available"])
        self.assertEqual(proposal["current"], ["role"])
        self.assertIn("№3 от №1", self.client.get("/vacancies/" + key + "/improvement").text)
        self.assertIn("Открыть продолжение", self.client.get("/vacancies/old").text)
        repeat = self.client.post("/vacancies/old/experiment", data={"resume": "true"}, follow_redirects=False)
        self.assertEqual(repeat.headers["location"], "/vacancies/" + key)
        self.assertEqual(self.invoke.await_count, 10)
        self.assertEqual(vacancies.get("old")["experiment"], summary)

    def test_correcting_an_assumption_counts_as_improvement(self):
        original = {
            **self.base, "id": "implicit",
            "criteria": ["Do code reviews and debugging"],
            "criterion_sub_checks": [["Do code reviews", "debugging"]],
            "facts": {"F1": "Руководил разработкой", "F7": "Разработал чат", "F16": "Проведение код-ревью"},
            "ranked": [["F1", "F7"]],
            "draft": {"matches": [{
                "index": 1, "status": "matched", "facts": ["F1", "F7"], "explanation": "",
                "sub_checks": [
                    {"check": "Do code reviews", "status": "confirmed", "fact_id": "F1"},
                    {"check": "debugging", "status": "confirmed", "fact_id": "F7",
                     "reason": "Отладка подразумевается при разработке."},
                ],
            }], "resume": "Создал чат", "letter": "Опыт разработки"},
        }
        vacancies.persist_report(original)
        self.search.return_value = [{"vector": [], "graph": {"F16": ["Code review"]}, "fused": ["F16"]}] * 2
        self.invoke.side_effect = [
            reply(Proposal(choice="direct_proof", reason="Исключить допущения")),
            reply(RetrievalGrades(grades=[CriterionGrade(index=1, relevant_fact_ids=["F16"], sufficient=True)])),
            reply(AtomicDraft(matches=[AtomicMatch(index=1, explanation="Есть ревью", sub_checks=[
                SubCheck(check="Do code reviews", status="confirmed", fact_id="F16"),
                SubCheck(check="debugging", status="needs_clarification", reason="Отладка явно не указана."),
            ])], resume="Проводил ревью", letter="Опыт ревью")),
            reply(Audit(issues=[])),
            reply(Comparison(
                grounded=True, preserves_evidence=True, usefulness="same", reason="Снято допущение",
                evidence_reviews=[EvidenceReview(
                    change_id=1, verdict="unsupported", reason="F7 описывает разработку, отладка не доказана."
                )],
            )),
        ]
        response = self.client.post("/vacancies/implicit/experiment", data={"trials": 1}, follow_redirects=False)
        key = response.headers["location"].split("/")[-1]
        result = vacancies.get(key)
        self.assertEqual(result["experiment"]["best_round"], 1, result["experiment"])
        self.assertEqual(result["draft"]["matches"][0]["facts"], ["F16"])
        payload = json.loads(self.invoke.await_args_list[-1].args[0][1][1])
        self.assertEqual(payload["disputed"][0]["prior_ids"], ["F7"])
        self.assertIn("F7", payload["facts"])
        prompt = self.client.post(f"/vacancies/{key}/improvement").text
        self.assertIn("Требование 1 · Do code reviews and debugging", prompt)
        self.assertIn("«debugging» · confirmed (F7) → needs_clarification", prompt)
        self.assertIn("Отладка явно не указана", prompt)
        self.assertIn("отладка не доказана", prompt)

    def test_supported_uncertain_and_unreviewed_losses_are_blocked(self):
        for verdict in ("supported", "uncertain", None):
            with self.subTest(verdict=verdict):
                responses = attempt("role", "better")
                check = responses[2]["parsed"].matches[0].sub_checks[0]
                check.status = "needs_clarification"
                check.fact_id = None
                if verdict:
                    responses[-1]["parsed"].evidence_reviews = [
                        EvidenceReview(change_id=1, verdict=verdict, reason="Проверка F1")
                    ]
                self.invoke.side_effect = responses
                result = self.series(trials=1)
                self.assertEqual(result["experiment"]["best_round"], 0)
                self.assertEqual(len(result["experiment"]["trials"]), 1)
                self.assertEqual(result["draft"], self.base["draft"])

    def test_old_report_reconstructs_loss_and_alternative_fact_from_log(self):
        saved = {
            **self.base, "id": "legacy", "criteria": ["Do code reviews"],
            "facts": {"F1": "Руководил командой", "F16": "Проведение код-ревью"},
            "draft": {"resume": "Опыт", "letter": "Письмо", "matches": [{
                "index": 1, "status": "matched", "facts": ["F1"], "explanation": "",
                "sub_checks": [{"check": "Do code reviews", "status": "confirmed", "fact_id": "F1"}],
            }]},
            "experiment": {
                "limit": 10, "used": 123, "budget": 500, "incomplete": False,
                "best_round": 0, "best_tokens": 100, "baseline_tokens": 100,
                "writer": "test", "reviewer": "test", "baseline_issues": 0,
                "diagnostics": [], "changes": [], "stop": "Завершено",
                "trials": [{
                    "number": 1, "parent": 0, "choice": "gaps", "label": "Пробелы",
                    "hypothesis": "Перепроверка", "tokens": 90, "issues": 0, "accepted": False,
                    "reason": "Потеряно подтверждение части требования.",
                }],
            },
        }
        vacancies.persist_report(saved)
        activity.begin("legacy", "Серия", kind="vacancy")
        activity.emit("legacy", "Автор", "Готов черновик оценки по требованиям", details={
            "оценки": [{"требование": 1, "статус": "gap", "факты": [], "атомы": [
                {"check": "Do code reviews", "status": "needs_clarification", "reason": "Нет прямой ссылки."},
            ]}],
        })
        activity.emit("legacy", "Оптимизатор", "Попытка 1 · отклонено", details={"number": 1})
        activity.emit("legacy", "Оптимизатор", "Готово", "done")
        path = "/vacancies/legacy"
        self.assertIn("Также проверить F16", self.client.get(path).text)
        for response in (self.client.get(path + "/improvement"), self.client.post(path + "/improvement")):
            self.assertIn("confirmed (F1) → needs_clarification", response.text)
            self.assertIn("Нет прямой ссылки", response.text)
            self.assertIn("проверить по снимку — F16", response.text)
            self.assertNotIn("Руководил командой", response.text)
        self.assertEqual(vacancies.get("legacy")["experiment"], saved["experiment"])

    def test_fixed_evidence_cost_is_comparable_but_not_charged_twice(self):
        activity.begin("fixed", "Engineer", kind="vacancy")
        for schema, tokens in (
            ("RetrievalGrades", 15), ("QueryRewrite", 10), ("RetrievalGrades", 15), ("AtomicDraft", 40),
        ):
            activity.emit("fixed", "Модель", "Запрашиваем модель", details={"схема": schema})
            activity.emit("fixed", "Модель", "Расход токенов", details={
                "входные_токены": tokens - 1, "выходные_токены": 1,
            })
        activity.emit("fixed", "Стенд", "Готово", "done")
        vacancies.persist_report({**self.base, "id": "fixed", "search_attempts": 2})
        first = attempt("direct_proof")
        del first[1]  # No retrieval grading on the fixed pool.
        self.invoke.side_effect = [*first, *attempt("single_search")]
        response = self.client.post("/vacancies/fixed/experiment", data={"trials": 2}, follow_redirects=False)
        key = response.headers["location"].split("/")[-1]
        path = "/vacancies/" + key
        summary = vacancies.get(key)["experiment"]
        self.assertEqual(len(summary["trials"]), 2, summary)
        writer, search = summary["trials"]
        self.assertEqual((writer["tokens"], writer["charged_tokens"]), (80, 40))
        self.assertFalse(writer["accepted"])
        self.assertEqual((search["tokens"], search["charged_tokens"]), (60, 60))
        self.assertTrue(search["accepted"])
        self.assertEqual(summary["used"], 180)
        self.assertEqual(self.search.await_count, 1)
        self.assertIn("Поиск из исходного отчёта", self.client.get(path).text)
        prompt = self.client.get(path + "/improvement").text
        self.assertIn("Новые вызовы анализа — 40", prompt)
        self.assertIn("AtomicDraft · запросов 2, с данными о расходе 2, учтено 40", prompt)

    def test_one_round_reuses_only_the_first_graded_pool_and_keeps_its_cost(self):
        original = {
            **self.base, "id": "two", "search_attempts": 2,
            "facts": {**self.base["facts"], "F2": "Second round only"}, "ranked": [["F1", "F2"]],
        }
        vacancies.persist_report(original)
        activity.begin("two", "Developer", kind="vacancy")

        def emit(message, **details):
            activity.emit("two", "Test", message, details=details)

        def request(schema):
            emit("Запрашиваем модель", схема=schema)
            emit("Расход токенов", входные_токены=18, выходные_токены=2)

        emit("Зафиксирована версия фактов", версия="fixed")
        emit("Подготовлены запросы по требованиям", запросы=[{"index": 1, "query": "Python"}])
        emit("Qdrant и граф вернули кандидатов", раунд=1, результаты=[
            {"запрос": "Python", "vector": ["F1"], "graph": {"F1": ["Python"]}, "fused": ["F1"]},
        ])
        request("RetrievalGrades")
        emit("Проверена релевантность выдачи", раунд=1, факты_по_требованиям=[["F1"]])
        request("QueryRewrite")
        request("RetrievalGrades")
        emit("Проверена релевантность выдачи", раунд=2, факты_по_требованиям=[["F1", "F2"]])
        request("AtomicDraft")
        request("Audit")
        activity.emit("two", "Test", "Done", "done")

        self.invoke.side_effect = [
            response for choice in ("single_search", "direct_proof", "no_repetition", "brief_reasons")
            for i, response in enumerate(attempt(choice)) if i != 1
        ]
        response = self.client.post("/vacancies/two/experiment", follow_redirects=False)
        key = response.headers["location"].split("/")[-1]
        result = vacancies.get(key)
        summary = result["experiment"]
        self.assertEqual(summary["best_round"], 1, summary)
        self.assertEqual(summary["best_search_tokens"], 20)
        self.assertEqual(summary["used"], 320)
        self.assertEqual(self.invoke.await_count, 16)
        self.search.assert_not_awaited()
        self.assertEqual(result["search_attempts"], 1)
        self.assertEqual(result["retrieval"][0]["graph"], {"F1": ["Python"]})
        self.assertEqual(result["ranked"], [["F1"]])
        self.assertEqual(vacancies.get("two")["ranked"], [["F1", "F2"]])
        for n, trial in enumerate(summary["trials"]):
            self.assertEqual((trial["charged_tokens"], trial["tokens"], trial["reused_search_tokens"]), (40, 60, 20))
            payload = json.loads(self.invoke.await_args_list[n * 4 + 1].args[0][1][1])
            self.assertEqual(payload["facts"], self.base["facts"])
        prompt = self.client.get(f"/vacancies/{key}/improvement").text
        self.assertIn("Поиск — 60 → 20", prompt)
        self.assertIn("Автор и ревьюер без повторов — 40 → 40", prompt)
        self.assertIn("Поиск из попытки №1", prompt)
        self.assertIn("Первый раунд исходного поиска", self.client.get(f"/vacancies/{key}").text)

        events = vacancies.load_run_events("two")
        for overrides in ({"fact_snapshot": "other"}, {"search_queries": ["Other"]}, {"facts": {"F2": "Else"}}):
            self.assertEqual(vacancy_experiment.first_round({**original, **overrides}, events), ({}, 0))
        unmetered = [e for e in events if e["message"] != "Расход токенов"]
        self.assertEqual(vacancy_experiment.first_round(original, unmetered), ({}, 0))
        # A rejected one-round trial must not replace the full pool.
        saved, cost, _ = vacancy_experiment.reusable_search(
            original, original, {"changes": [], "baseline_search_tokens": 60}, "letter", events,
        )
        self.assertEqual((saved["ranked"], cost), (original["ranked"], 60))

    def test_adjacent_experience_does_not_prove_specific_actions(self):
        checks = ["Extend Java / Spring endpoints", "Work with designers",
                  "design handover to production", "client-facing flows", "React"]
        state = {
            "criteria": ["Full stack"], "criterion_sub_checks": [checks], "language": "en",
            "ranked": [["F1", "F2"]], "facts": {"F1": "Реализовал бизнес-логику на Java.",
                                               "F2": "Разработал интерфейс на React для отчётов."},
        }
        draft = AtomicDraft(matches=[AtomicMatch(
            index=1, explanation="All requirements met", proposal="Extended endpoints", proposal_fact="F1",
            sub_checks=[SubCheck(check=check, status="confirmed", fact_id="F1" if i == 0 else "F2")
                        for i, check in enumerate(checks)],
        )], resume="React", letter="Built React interfaces for reporting.")
        result = vacancy_flow.atomic_results(state, draft)
        match = result.matches[0]
        self.assertEqual(match.status, "partial")
        self.assertEqual(match.facts, ["F2"])
        self.assertEqual((match.explanation, match.proposal, match.proposal_fact), ("", "", ""))
        self.assertEqual([a.fact_id for a in match.sub_checks], [None] * 4 + ["F2"])
        self.assertEqual(result.letter, draft.letter)
        state["facts"] = {
            "F1": "Расширял эндпоинты Java / Spring.",
            "F2": "Работал с дизайнерами от передачи макетов до релиза клиентских сценариев на React.",
        }
        self.assertEqual(vacancy_flow.atomic_results(state, draft).matches[0].status, "matched")

    def test_cheaper_only_because_of_revision_is_not_a_win(self):
        # First pass 63, revision 60, candidate 60. The first-pass saving is below 5%.
        original = {**self.base, "id": "revised", "review_history": [["Correct the role"], []]}
        vacancies.persist_report(original)
        activity.begin("revised", "Developer", kind="vacancy")
        for schema, tokens in (("AtomicDraft", 33), ("Audit", 30), ("AtomicDraft", 30), ("Audit", 30)):
            activity.emit("revised", "Model", "Запрашиваем модель", details={"схема": schema})
            activity.emit("revised", "Model", "Расход токенов", details={
                "входные_токены": tokens - 2, "выходные_токены": 2,
            })
        activity.emit("revised", "Lab", "Done", "done")
        self.invoke.side_effect = attempt("priorities")
        response = self.client.post("/vacancies/revised/experiment", data={"trials": 1}, follow_redirects=False)
        key = response.headers["location"].split("/")[-1]
        summary = vacancies.get(key)["experiment"]
        self.assertEqual(summary["baseline_tokens"], 123)
        self.assertEqual(summary["baseline_first_pass"], 63)
        self.assertEqual(summary["best_round"], 0)
        trial = summary["trials"][0]
        self.assertEqual(trial["first_pass_tokens"], 60)
        self.assertIn("экономия 5% не подтверждена", trial["reason"])
        self.assertEqual(summary["used"], 100)
        self.assertIn("Повторы автора и ревьюера — 60 → 60", self.client.get(f"/vacancies/{key}/improvement").text)

        # A historical win is annotated without rewriting the original decision.
        summary.pop("baseline_first_pass")
        summary.update(best_round=1, best_tokens=60)
        trial.update(accepted=True, reason="При равном качестве сэкономлено не менее 5% токенов.")
        vacancy_experiment.restore_costs(
            summary, vacancies.load_run_events("revised"), vacancies.load_run_events(key),
        )
        self.assertEqual(summary["best_first_pass"], 60)
        self.assertIn("экономия 5% не подтверждена", trial["cost_warning"])
        self.assertTrue(trial["accepted"])

    def test_first_pass_counts_both_retrieval_rounds_and_separates_rewrites(self):
        cost = vacancy_experiment.analysis_cost([
            ("Criteria", 50), ("RetrievalGrades", 10), ("QueryRewrite", 5), ("RetrievalGrades", 8),
            ("AtomicDraft", 20), ("Audit", 25), ("AtomicDraft", 40), ("Audit", 30),
        ])
        self.assertEqual(cost, (138, 23, 68))
        self.assertEqual(vacancy_experiment.analysis_cost([
            ("AtomicDraft", 20), ("Audit", 25), ("Audit", 12),
        ], reused=23), (80, 23, 68))

    def test_proposals_prioritize_required_and_distinct_sources_on_draft_and_revision(self):
        state = {
            **self.base, "criteria": ["Task"] * 5, "criterion_sub_checks": [["Task"]] * 5,
            "priorities": ["preferred", "preferred", "responsibility", "required", "required"],
            "facts": {key: "Completed task" for key in ("F1", "F2", "F3", "F4")},
            "ranked": [["F1", "F2", "F3", "F4"]] * 5,
        }
        draft = AtomicDraft(matches=[
            AtomicMatch(index=i, explanation="Done", proposal=f"Completed task {i}", proposal_fact=key,
                        sub_checks=[SubCheck(check="Task", status="confirmed", fact_id=key)])
            for i, key in enumerate(["F1", "F2", "F3", "F1", "F4"], 1)
        ], resume="Experience", letter="Letter")
        with patch("lab.vacancy_flow.ask", new=AsyncMock(return_value=draft)):
            first = asyncio.run(vacancy_flow.draft(state))["draft"]
            revised = asyncio.run(vacancy_flow.revise({**state, "issues": ["Fix"]}))["draft"]
        for result in (first, revised):
            self.assertEqual(len(result["matches"]), 5)
            self.assertEqual([m["proposal_fact"] for m in result["matches"]], ["", "", "F3", "F1", "F4"])
            self.assertEqual([m["status"] for m in result["matches"]], ["matched"] * 5)
            self.assertEqual(result["letter"], "Letter")
            self.assertFalse(result["matches"][0]["proposal"])
            compact = vacancy_experiment.comparison_draft(result)
            self.assertNotIn("proposal", compact["matches"][0])
            self.assertEqual(compact["letter"], result["letter"])
            self.assertEqual(compact["matches"][3]["proposal"], "Completed task 4")

    def test_no_evidence_loss(self):
        empty = {**self.base, "draft": {"matches": [{"index": 1, "status": "gap", "facts": []}]}}
        self.assertIsNotNone(regression(self.base, empty))

    def test_manual_failure_keeps_journal_and_prompt(self):
        with patch("lab.vacancies.invoke_graph", side_effect=ValueError("mock")):
            response = self.client.post(
                "/vacancies/analyze", data={"mode": "live", "text": "Python", "facts": "Python"},
                headers={"accept": "text/html"}, follow_redirects=False,
            )
        self.assertEqual(response.status_code, 303)
        key = response.headers["location"].split("/")[-1]
        self.assertEqual(activity.status(key), "failed")
        self.assertIn("ValueError", self.client.post(f"/vacancies/{key}/improvement").text)
