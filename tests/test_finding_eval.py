import unittest

from lab.finding_eval import evaluate_findings, final_review_eval


class ReviewEvidence(unittest.TestCase):
    def setUp(self):
        self.artifact = {
            "brief": "Клиент получает уведомление об оплате.",
            "spec": {
                "requirements": [
                    {
                        "key": "PAY",
                        "title": "Оплата",
                        "acceptance": "Клиент получает один чек.",
                    }
                ],
                "questions": ["Кто отвечает за возврат?"],
            },
            "estimate": {
                "rows": [
                    {
                        "key": "PAY",
                        "title": "Оплата",
                        "basis": "Учли проверку квитанции.",
                    }
                ]
            },
        }

    def test_labelled_evidence_cases(self):
        for kind, verdict, quote, expected in [
            ("defect", "confirm", "Клиент получает один чек.", "grounded"),
            ("defect", "dispute", "Клиент получает один чек.", "manual"),
            ("question", "confirm", "Кто отвечает за возврат?", "clarify"),
            ("external", "confirm", "Учли проверку квитанции.", "manual"),
            ("defect", "confirm", "Выдуманная цитата.", "manual"),
            ("defect", "confirm", "Клиент", "manual"),
            ("defect", "single", "Клиент получает уведомление об оплате.", "manual"),
        ]:
            with self.subTest(kind=kind, verdict=verdict, quote=quote):
                item = {
                    "issue": "Замечание",
                    "kind": kind,
                    "verdict": verdict,
                    "evidence": quote,
                }
                actual = evaluate_findings([item], self.artifact)
                self.assertEqual(actual["items"][0]["group"], expected)
                self.assertEqual(actual["counts"][expected], 1)

    def test_saved_legacy_report_uses_only_final_stage(self):
        state = dict(
            self.artifact,
            history=[
                {"stage": "Проверка ТЗ", "issues": ["Доработать оплату"]},
                {
                    "stage": "Проверка сметы и ТЗ",
                    "findings": [
                        {
                            "issue": "Неясна фраза «Учли проверку квитанции.»",
                            "verdict": "confirm",
                        },
                        {"issue": "Нет достаточных данных", "verdict": "confirm"},
                    ],
                },
            ],
        )
        result = final_review_eval(state)
        self.assertEqual([i["group"] for i in result["items"]], ["grounded", "manual"])
        self.assertEqual(result["items"][0]["source"], "Смета · PAY")
        state["history"].pop()
        self.assertIsNone(final_review_eval(state))


class HumanLabels(unittest.TestCase):
    def test_relabel_and_export(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from fastapi.testclient import TestClient

        from lab import storage, web

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "LAB_DB": str(Path(tmp) / "reports.db"),
                    "ACTIVITY_DB": str(Path(tmp) / "events.db"),
                },
            ),
            TestClient(web.app) as client,
        ):
            state = {
                "run_id": "old",
                "created": "date",
                "spec": {"title": "Проверка", "requirements": []},
                "brief": "Нужна корзина",
                "estimate": {"rows": []},
                "history": [
                    {"stage": "Проверка сметы и ТЗ", "issues": ["Уточнить валюту"]}
                ],
            }
            storage.save(state)
            item = client.get("/api/runs/old").json()["review_eval"]["items"][0]
            path = "/runs/old/feedback/" + item["id"]
            self.assertEqual(client.get("/runs/old/feedback.jsonl").text, "")
            for label in ("noise", "useful"):
                self.assertEqual(
                    client.post(
                        path, data={"label": label}, follow_redirects=False
                    ).status_code,
                    303,
                )
            self.assertEqual(
                client.get("/runs/old/feedback.jsonl").json()["finding"]["label"],
                "useful",
            )
            self.assertEqual(
                client.post(path + "bad", data={"label": "noise"}).status_code, 404
            )
            self.assertEqual(client.post(path, data={"label": "bad"}).status_code, 422)
