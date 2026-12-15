"""The lab uses isolated DBs and metered synthetic outputs; no paid calls."""

import os
import tempfile
import unittest
from contextlib import closing
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from lab.vacancy_agentic_search import CriterionGrade, RetrievalGrades
from lab.vacancy_atoms import AtomicDraft
from lab.vacancy_review import Audit

from lab import storage, vacancies, web, vacancy_activity as trace, vacancy_flow as flow
from lab import vacancy_lab as lab, vacancy_metrics as metrics, vacancy_versions as versions


def fixture(i=0):
    return {
        "id": f"source{i}", "title": f"Engineer {i}", "text": f"Job {i} Python", "mode": "live",
        "language": "en", "criteria": ["Python"], "criterion_sub_checks": [["Python"]],
        "facts": {"F1": "Used Python", "F2": "Used Java"}, "ranked": [["F1"]], "issues": [],
        "draft": {"matches": [{"index": 1, "status": "matched", "facts": ["F1"], "explanation": "Yes",
                                "sub_checks": [{"check": "Python", "status": "confirmed", "fact_id": "F1"}]}],
                  "letter": "I used Python.", "resume": "Python"},
    }


class Lab(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {
            "LAB_DB": tmp + "/lab.db", "ACTIVITY_DB": tmp + "/activity.db",
            "MODEL_API_KEY": "test", "WRITER_MODEL": "author", "REVIEWER_MODEL": "reviewer",
        }))
        self.client = self.enterContext(TestClient(web.app))
        self.mock = self.enterContext(patch("lab.vacancy_lab.invoke_graph", side_effect=self.graph))
        self.keys = []
        self.path = lab.BASE

    async def graph(self, workflow, inputs, **kwargs):
        self.assertNotIn("gold", inputs)
        self.assertEqual(flow.start_at(inputs), "draft" if "ranked" in inputs else "decompose_query")
        budget = trace.current_budget.get()
        if "ranked" not in inputs:
            budget.record({"input_tokens": 8, "output_tokens": 2}, "RetrievalGrades")
        budget.record({"input_tokens": 30 if inputs["agent_changes"] else 50, "output_tokens": 10}, "AtomicDraft")
        budget.record({"input_tokens": 20, "output_tokens": 10}, "Audit")
        return {**fixture(), **inputs, "retrieval": [], "search_attempts": 1}

    def seed(self, count=10):
        for i in range(count):
            vacancies.persist_report(fixture(i))
        with closing(storage.connect()) as db:
            self.keys = [c["id"] for c in versions.dataset(db)]
        for key in self.keys:
            res = self.client.post(self.path + "/cases/" + key, data={
                "revision": 0, "reviewed": "yes", "s1": "matched", "f1": "F1",
            }, follow_redirects=False)
            self.assertEqual(res.status_code, 303, res.text)

    def series(self, **options):
        response = self.client.post(self.path + "/run", data={"choice": "direct_proof", **options},
                                    follow_redirects=False)
        self.assertEqual(response.status_code, 303, response.text)
        path = response.headers["location"]
        with closing(storage.connect()) as db:
            return path, lab.fetch_run(db, path.split("/")[-1])

    def test_curated_copy_keeps_hints_and_manual_confirmation(self):
        report = fixture()
        report.update(text="Remote Python Java", criteria=["Remote", "Python"],
                      search_queries=["where", "Py"], criterion_sub_checks=[["Remote"], ["Python"]],
                      ranked=[[], ["F1"]], priorities=["required", "required"])
        report["draft"]["matches"][0]["index"] = 2
        vacancies.persist_report(report)
        plan = {"excluded": [{"index": 1, "quote": "Remote", "reason": "Формат работы"}],
                "added": [{"quote": "Java", "priority": "preferred"}]}
        with closing(storage.connect()) as db, db:
            key = versions.dataset(db)[0]["id"]
            db.execute("INSERT INTO vl_curations(id,plan) VALUES (?,?)", (key, versions.encode(plan)))
            view = versions.dataset(db)[0]["report"]
            self.assertEqual(view["criteria"], ["Python", "Java"])
            self.assertEqual(view["search_queries"], ["Py", "Java"])
            self.assertEqual(view["priorities"], ["required", "preferred"])
            self.assertEqual(view["draft"]["matches"][0]["index"], 1)
            self.assertEqual(view["criterion_sub_checks"], [["Python"], ["Java"]])
            self.assertEqual(view["ranked"], [["F1"], []])
            gold = metrics.validate_gold(view, [("matched", ["F1"]), ("matched", ["F2"])])
            db.execute("UPDATE vl_cases SET gold=?", (versions.encode([
                dict(row, author="codex", note="Есть опыт") for row in gold]),))
            self.assertNotIn("Есть опыт", versions.encode(view))
        url = self.path + "/cases/" + key
        self.assertIn("Разметка Codex", self.client.get(self.path).text)
        page = self.client.get(url).text
        self.assertIn("Есть опыт", page)
        self.assertIn("Формат работы", page)
        self.assertIn("Добавлено по тексту вакансии", page)
        response = self.client.post(url, data={"reviewed": "yes", "revision": 0, "s1": "matched",
                                               "f1": "F1", "s2": "matched", "f2": "F2"})
        self.assertIn("Проверен вручную", response.text)
        with closing(storage.connect()) as db:
            case = versions.dataset(db)[0]
            self.assertEqual(case["gold"], gold)
            self.assertEqual(case["revision"], 1)
            self.assertEqual(case["plan"], plan)
            self.assertIn("Remote", db.execute("SELECT report FROM vacancy_reports").fetchone()[0])
        with self.assertRaises(ValueError):
            versions.curate(fixture(), {"excluded": [], "added": [{"quote": "Missing", "priority": "required"}]})

    def test_dataset_dedup_gold_and_pilot(self):
        self.seed(1)
        vacancies.persist_report({**fixture(), "id": "extra"})
        vacancies.persist_report({**fixture(), "id": "other", "facts": {"F1": "Different"}})
        vacancies.persist_report({**fixture(), "id": "experiment", "previous_report": "source0"})
        with closing(storage.connect()) as db:
            cases = versions.dataset(db)
        self.assertEqual(len(cases), 2)
        self.assertEqual({c["split"] for c in cases}, {"train"})
        self.assertIsNone(cases[1]["gold"])
        url = self.path + "/cases/" + self.keys[0]
        self.assertEqual(self.client.get(self.path).status_code, 200)
        self.assertIn("Used Python", self.client.get(url).text)
        for data in ({"s1": "gap", "f1": "F1"}, {"s1": "matched", "f1": "F99"}, {"s1": "partial"}):
            self.assertEqual(self.client.post(url, data={**data, "reviewed": "yes", "revision": 1}).status_code, 422)
        path, run = self.series()
        self.assertEqual(run["state"], "pilot", run)
        self.assertEqual(run["result"]["used"], 340)
        self.assertEqual(run["result"]["calls"], {"RetrievalGrades": 2, "AtomicDraft": 4, "Audit": 4})
        self.assertEqual(self.client.post(path + "/publish", data={"checked": "yes"}).status_code, 409)
        self.assertIn("Пробный замер", self.client.get(path).text)

    def test_publish_production_and_rollback(self):
        self.seed()
        path, run = self.series()
        self.assertEqual(run["state"], "eligible", run["result"]["scores"])
        self.assertEqual(len(run["result"]["pairs"]), 20)
        self.assertEqual(run["result"]["used"], 3400)
        self.assertIn("Публикация", self.client.get(path).text)
        codex = self.client.get(path + "/codex").text
        self.assertNotIn(self.keys[2][:12], codex)
        self.assertNotIn("Used Python", codex)
        self.assertEqual(self.client.post(path + "/publish").status_code, 409)
        self.assertEqual(self.client.post(self.path + "/versions/" + run["candidate"] + "/activate").status_code, 409)
        self.assertEqual(self.client.post(path + "/publish", data={"checked": "yes"}, follow_redirects=False).status_code, 303)
        self.assertEqual(self.client.post(path + "/publish", data={"checked": "yes"}).status_code, 409)
        with patch("lab.vacancies.invoke_graph", return_value=fixture()) as graph:
            self.client.post("/vacancies/analyze", data={"mode": "live", "text": "New role", "facts": "Used Python"})
            inputs = graph.await_args.args[1]
            self.assertEqual(flow.start_at(inputs), "extract")
            self.assertEqual(inputs["agent_version"], run["candidate"])
            self.assertIn("Предпочти прямое", flow.writer_hints(inputs))
        self.assertEqual(self.client.post(self.path + "/versions/" + run["base"] + "/activate").status_code, 200)
        with closing(storage.connect()) as db:
            self.assertEqual(versions.active(db)[1]["changes"], [])

    def test_stale_labels_and_interruption_block_release(self):
        self.seed()
        path, run = self.series()
        self.client.post(self.path + "/cases/" + self.keys[0], data={"reviewed": "yes", "s1": "gap", "revision": 1})
        self.assertEqual(self.client.post(path + "/publish", data={"checked": "yes"}).status_code, 409)
        path, stopped = self.series(budget=1000)
        self.assertEqual(stopped["state"], "stopped")
        self.assertEqual(self.client.post(path + "/publish", data={"checked": "yes"}).status_code, 409)

    def test_real_graph_uses_configuration_without_proposal_or_comparison(self):
        from lab.observability import invoke_graph
        self.seed(1)
        raw = AIMessage(content="", usage_metadata={"input_tokens": 18, "output_tokens": 2, "total_tokens": 20})
        model = Mock()
        seen = []

        async def ask(messages):
            seen.append(messages)
            schema = model.with_structured_output.call_args.args[0]
            output = {
                RetrievalGrades: RetrievalGrades(grades=[CriterionGrade(index=1, relevant_fact_ids=["F1"], sufficient=True)]),
                AtomicDraft: AtomicDraft.model_validate(fixture()["draft"]), Audit: Audit(issues=[]),
            }[schema]
            return {"raw": raw, "parsed": output, "parsing_error": None}

        model.with_structured_output.return_value.ainvoke = ask
        with (patch("lab.vacancy_lab.invoke_graph", invoke_graph),
              patch("lab.vacancy_flow.chat", return_value=model),
              patch("lab.vacancy_flow.call_search", new=AsyncMock(return_value=[
                  {"vector": ["F1"], "graph": {}, "fused": ["F1"]},
              ])) as search):
            _, run = self.series()
        self.assertEqual(run["state"], "pilot", run)
        self.assertEqual(search.await_count, 2)
        self.assertEqual(len(seen), 10)
        self.assertEqual(sum("Предпочти прямое" in msgs[0][1] for msgs in seen), 2)
        self.assertEqual(run["result"]["used"], 200)
        self.assertEqual(run["result"]["scores"]["train"]["base"]["tokens"], 120)
        self.assertEqual(run["result"]["scores"]["train"]["candidate"]["tokens"], 120)

    def test_gate_stops_before_test_and_codex_excludes_holdout(self):
        self.seed()
        async def regress(workflow, inputs, **kwargs):
            result = await self.graph(workflow, inputs, **kwargs)
            if inputs["agent_changes"]:
                result["draft"]["matches"][0]["facts"] = ["F2"]
            return result
        self.mock.side_effect = regress
        path, run = self.series()
        self.assertEqual(run["state"], "rejected")
        self.assertEqual(list(run["result"]["scores"]), ["train"])
        task = self.client.get(path + "/codex").text
        self.assertIn("Лишнее подтверждение", task)
        self.assertNotIn(self.keys[2][:12], task)
        self.assertEqual(self.client.post(path + "/publish", data={"checked": "yes"}).status_code, 409)
        self.assertEqual(self.client.post(self.path + "/run", data={"choice": "direct_proof"}).status_code, 422)

    def test_wrong_evidence_and_pseudoreplication(self):
        report = fixture()
        gold = metrics.validate_gold(report, [("matched", ["F1"])])
        ok = metrics.score(report, gold)
        report["draft"]["matches"][0].update(facts=["F2"])
        bad = metrics.score(report, gold)
        self.assertEqual(bad["errors"]["unsupported"], [1])
        pairs = [{"case": str(i), "vacancy": "one", "base": dict(ok, tokens=100, first=100),
                  "candidate": dict(bad, tokens=20, first=20)} for i in range(10)]
        result = metrics.compare(pairs)
        self.assertEqual(result["cases"], 1)
        self.assertTrue(result["failures"])
        self.assertEqual(result["candidate"]["unsupported"], 10)
