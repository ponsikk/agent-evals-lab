import os
import unittest

import httpx

from lab.domain import BASE, CHANGE
from lab.evaluation import evaluate


class Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = httpx.Client(
            base_url=os.getenv("LAB_URL", "http://localhost:8000"), timeout=180
        )

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_demo_matrix(self):
        for brief, complete_total in [(BASE, 18000), (CHANGE, 30000)]:
            for policy in ("baseline", "final", "staged"):
                with self.subTest(brief=brief, policy=policy):
                    resp = self.client.post(
                        "/api/runs", json={"brief": brief, "policy": policy}
                    )
                    self.assertEqual(resp.status_code, 201, resp.text)
                    run = resp.json()
                    self.assertEqual(
                        run["estimate"]["assisted_rub"],
                        complete_total - (3000 if policy == "baseline" else 0),
                    )
                    self.assertEqual(
                        all(c["ok"] for c in run["checks"]), policy != "baseline"
                    )
                    self.assertEqual(
                        sum(e["stage"] == "Расчёт сметы" for e in run["history"]),
                        2 if policy == "final" else 1,
                    )
                    self.assertIn(
                        "search_similar_work",
                        [e["tool"] for e in run["estimate"]["tools"]],
                    )
                    path = "/runs/" + run["run_id"]
                    for suffix in ("", "/spec.md", "/audit.md"):
                        self.assertEqual(
                            self.client.get(path + suffix).status_code, 200
                        )
                    run["estimate"]["rows"][0]["assisted_rub"] += 1
                    self.assertFalse(evaluate(run)[0]["ok"])

    def test_revision(self):
        old = self.client.post("/api/runs", json={"brief": BASE}).json()
        result = self.client.post(
            "/api/runs", json={"brief": CHANGE, "previous": old["run_id"]}
        )
        self.assertEqual(result.status_code, 201, result.text)
        diff = result.json()["comparison"]
        self.assertEqual(diff["delta"], 12000)
        self.assertEqual({r["key"] for r in diff["rows"]}, {"series", "series_qa"})

    def test_input_and_html(self):
        self.assertEqual(
            self.client.post("/api/runs", json={"brief": "Другой бриф"}).status_code,
            422,
        )
        self.assertEqual(self.client.get("/").status_code, 200)
        r = self.client.post(
            "/start", data={"fixture": "base", "policy": "baseline", "mode": "demo"}
        )
        self.assertEqual(r.status_code, 303, r.text)
        self.assertIn("Скачать протокол", self.client.get(r.headers["location"]).text)
