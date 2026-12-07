import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from lab import web
from lab.vacancy_flow import Audit, Criteria, Draft, Match, SearchDecision
from lab.vacancy_graph import entities, evidence_paths
from lab.vacancy_sources import rvc_link, telegram_message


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

    def test_eval_rejects_overclaim_and_wrong_evidence(self):
        from lab.vacancy_evals import grade

        result = grade(
            [
                {"index": 3, "status": "matched", "facts": ["F2"]},
                {"index": 1, "status": "matched", "facts": ["F3"]},
            ]
        )
        self.assertEqual(result["passed"], 0)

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
            self.assertEqual(c.get(path + "/export/letter").status_code, 409)
            self.assertEqual(
                c.post(path + "/approve", follow_redirects=False).status_code, 303
            )
            self.assertIn("учебном", c.get(path + "/export/letter").text)

            async def judge(role, schema, instruction, data):
                if schema is Criteria:
                    return Criteria(quotes=["Нужен GraphRAG"], language="ru")
                if schema is SearchDecision:
                    return SearchDecision(index=0, query="", reason="Достаточно данных")
                if schema is Draft:
                    return Draft(
                        matches=[
                            Match(
                                index=1,
                                status="matched",
                                facts=["F8"],
                                explanation="Вымышленная ссылка",
                            )
                        ],
                        resume="Эксперт по GraphRAG",
                        letter="Владею GraphRAG",
                    )
                return Audit(issues=["Графовый опыт не подтверждён"])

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
            self.assertIn("Недействительная ссылка", c.get(bad).text)
            self.assertEqual(c.post(bad + "/approve").status_code, 409)
