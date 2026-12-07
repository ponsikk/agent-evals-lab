import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from lab import semantic, web


def verdict(document, conflict, retry):
    lines = document.splitlines()
    return semantic.Verdict(
        decisions=[
            semantic.Decision(
                criterion=key,
                status=status,
                quote=line if status != "missing" else "",
                reason="Проверен результат операции.",
            )
            for (key, status), line in zip(
                (("conflict", conflict), ("retry", retry)), lines, strict=True
            )
        ]
    )


class SemanticTests(unittest.TestCase):
    def test_same_key_opposite_meaning_and_quote(self):
        _, doc, expected = semantic.CASES[2]
        result = verdict(doc, "met", "met")
        rows = semantic.score(result, doc, expected)
        self.assertTrue(rows[0]["ok"])
        self.assertFalse(rows[1]["ok"])
        result.decisions[1].status = "contradicted"
        result.decisions[1].quote = "Несуществующая цитата"
        self.assertFalse(semantic.score(result, doc, expected)[1]["evidence_ok"])
        result.decisions[1].criterion = "conflict"
        with self.assertRaises(ValueError):
            semantic.score(result, doc, expected)

    def test_blind_calls_persist_and_provider_failure_is_not_a_pass(self):
        seen = []
        scripted = [("met", "met"), ("met", "missing"), ("met", "contradicted")]

        async def judge(role, schema, instruction, payload):
            self.assertEqual(set(payload), {"brief", "criteria", "specification"})
            seen.append(payload["specification"])
            if len(seen) == 4:
                raise RuntimeError("fixture")
            return verdict(seen[-1], *scripted[len(seen) - 1])

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "LAB_DB": str(Path(tmp) / "lab.db"),
                    "ACTIVITY_DB": str(Path(tmp) / "events.db"),
                    "MODEL_API_KEY": "fixture",
                    "REVIEWER_MODEL": "fixture/reviewer",
                },
            ),
            patch.object(semantic, "structured", AsyncMock(side_effect=judge)),
            TestClient(web.app) as client,
        ):
            self.assertEqual(client.get("/semantic").status_code, 200)
            r = client.post("/semantic", follow_redirects=False)
            self.assertEqual(r.status_code, 303)
            url = r.headers["location"]
            self.assertIn("6 / 8", client.get(url).text)
            report = client.get("/api" + url).json()
            self.assertFalse(report["ok"])
            self.assertEqual(report["cases"][3]["error"], "RuntimeError")
            self.assertEqual(len(set(seen)), 4)
            self.assertIn(url, client.get("/semantic").text)
