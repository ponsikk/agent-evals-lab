"""Synthetic regression cases for the vacancy evidence pipeline."""

import unittest
from unittest.mock import AsyncMock, patch

import httpx
from openai import APIConnectionError

from lab import vacancy_flow as flow
from lab.vacancy_atoms import AtomicDraft, missing_action_source
from lab.vacancy_graph import entities, evidence_paths
from lab.vacancy_review import Audit, review_findings


class EvidenceGuards(unittest.IsolatedAsyncioTestCase):
    async def test_lab_stops_before_paying_for_an_unscorable_retry(self):
        client = AsyncMock()
        client.ainvoke.side_effect = APIConnectionError(request=httpx.Request("POST", "https://example.test"))
        meter = flow.trace.Budget(5000, require_known_cost=True)
        with self.assertRaises(flow.trace.ConnectionInterrupted):
            await flow.request_model(client, [], "test", {}, 1, meter)
        self.assertEqual(client.ainvoke.await_count, 1)
        self.assertEqual(meter.lost_requests, 1)

    async def test_large_pinned_plan_keeps_indices_and_earlier_evidence(self):
        size = 23
        queries = [{"index": i, "query": f"Skill {i}"} for i in range(1, size+1)]
        state = {
            "criteria": [item["query"] for item in queries],
            "active_queries": queries,
            "facts": {f"F{i}": str(i) for i in range(1, size+1)},
            "ranked": [[f"F{i}"] for i in range(1, size+1)],
            "retrieval": [{} for _ in queries], "search_attempts": 2,
            "prior_relevant": [[] for _ in queries],
        }
        state["prior_relevant"][0] = ["F2", "F3", "F4", "F5", "F6"]
        batches = []

        async def model(role, schema, prompt, data):
            indices = [row["index"] for row in data["requirements"]]
            batches.append(indices)
            if schema is flow.RetrievalGrades:
                self.assertEqual(set(data["facts"]), {f"F{i}" for i in indices})
                return schema(grades=[dict(index=i, relevant_fact_ids=[f"F{i}"], sufficient=False)
                                      for i in indices])
            # Out-of-batch indices must not take precedence over the actual next batch.
            rows = [dict(index=i, query=f"Alternative {i}") for i in indices]
            if indices[0] == 1:
                rows[-1] = dict(index=size, query="Wrong batch")
            return schema(queries=rows)

        with patch.object(flow, "ask", side_effect=model):
            graded = await flow.grade_retrieval(state)
            result = await flow.rewrite_query({**state, **graded})
        self.assertEqual(batches, [list(range(1, 16)), list(range(16, 24))] * 2)
        self.assertEqual(graded["ranked"][0], state["prior_relevant"][0])
        self.assertEqual(graded["ranked"][-1], ["F23"])
        self.assertEqual(result["active_queries"][-1], {"index": 23, "query": "Alternative 23"})

    async def test_direct_source_can_replace_a_wrong_citation_without_moving_an_edit(self):
        check = "Supporting a live product"
        data = {"criteria": [check], "criterion_sub_checks": [[check]], "language": "en",
                "active_queries": [{"index": 1, "query": check}], "search_attempts": 1,
                "facts": {"F1": "Stack: Java", "F2": "Поддержка готового продукта.",
                          "F3": "Без опыта поддержки продукта"},
                "ranked": [["F1"]], "prior_relevant": [[]], "retrieval": [{}]}
        grade = flow.RetrievalGrades(grades=[dict(index=1, relevant_fact_ids=["F1"], sufficient=True)])
        with patch.object(flow, "ask", return_value=grade):
            ranked = await flow.grade_retrieval(data)
        self.assertEqual(ranked["ranked"], [["F1", "F2"]])
        draft = AtomicDraft(matches=[dict(index=1, explanation="F1",
                                           sub_checks=[dict(check=check, fact_id="F1", status="confirmed")],
                                           proposal="Used Java", proposal_fact="F1")],
                            letter="Hello", resume="Profile")
        self.assertEqual(flow.atomic_results(data, draft).matches[0].status, "gap")
        match = flow.atomic_results({**data, **ranked}, draft).matches[0]
        self.assertEqual((match.status, match.facts, match.proposal), ("matched", ["F2"], ""))

    def test_adjacent_skills_are_not_actions(self):
        samples = [
            ("Проектирование баз данных", "PostgreSQL, Redis", "Проектировал базы данных"),
            ("Build Docker images", "Stack: Docker", "Built container images"),
            ("AI coding assistants", "Built an AI dashboard", "Used GitHub Copilot to write tests"),
            ("Supporting a live product", "Java, SQL", "Сопровождение продукта в эксплуатации"),
        ]
        for req, stack, direct in samples:
            with self.subTest(req=req):
                self.assertTrue(missing_action_source(req, stack))
                self.assertFalse(missing_action_source(req, direct))
        self.assertTrue(missing_action_source("code reviews", "Reviewed code", "English for code reviews"))
        self.assertFalse(missing_action_source("code reviews", "Reviewed code in English", "English for code reviews"))
        self.assertFalse(missing_action_source("code reviews", "Reviewed code", "Code reviews and English"))

    def test_unverified_edit_is_removed_while_proof_survives(self):
        data = {"criteria": ["Docker"], "criterion_sub_checks": [["Docker"]],
                "facts": {"F1": "Worked with Docker"}, "ranked": [["F1"]], "language": "en"}
        draft = AtomicDraft(matches=[dict(index=1, explanation="Docker",
                                           sub_checks=[dict(check="Docker", fact_id="F1", status="confirmed")],
                                           proposal="Built Docker images", proposal_fact="F1")],
                            letter="Hello", resume="Profile")
        match = flow.atomic_results(data, draft).matches[0]
        self.assertEqual((match.status, match.facts, match.proposal), ("matched", ["F1"], ""))

    def test_search_neighbors_are_not_literal_proof(self):
        facts = {"F1": "Поддержка готового продукта", "F2": "Рефакторинг модулей",
                 "F3": "Обновление технической документации"}
        queries = ["Supporting a live product", "Easy to maintain", "Technical documentation"]
        self.assertEqual([r["fused"] for r in evidence_paths(facts, queries, [[], [], []])],
                         [["F1"], ["F2"], ["F3"]])
        self.assertFalse(entities("easy to maintain"))

    def test_review_quote_must_belong_to_the_specific_edit(self):
        draft = {"matches": [{"index": 1, "proposal": "wrote tests"},
                             {"index": 2, "proposal": "built API"}], "resume": "", "letter": ""}
        for quote, index, found in [("built API", 1, False), ("tests built", None, False),
                                    ("built API", 2, True), ("built API", None, True)]:
            audit = Audit(issues=[dict(issue_type="unsupported_claim", field="proposal",
                                       quote=quote, index=index, comment="Missing source")])
            changes, errors, _ = review_findings(draft, audit, {})
            self.assertEqual((bool(changes), bool(errors)), (found, not found))
