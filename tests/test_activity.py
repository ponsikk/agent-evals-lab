"""Run against a running web container; unit cases use isolated on-disk journals."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient

from lab import activity, web


class Timeline(unittest.TestCase):
    def test_disconnect_and_resume(self):
        with httpx.Client(
            base_url=os.getenv("LAB_URL", "http://localhost:8000"), timeout=45
        ) as client:
            started = client.post(
                "/start", data={"mode": "demo", "policy": "staged", "watch": "true"}
            )
            self.assertEqual(started.status_code, 303)
            key = started.headers["location"].split("/")[2]
            url = f"/api/runs/{key}/events"
            with client.stream("GET", url) as response:
                self.assertEqual(response.status_code, 200)
                first = next(
                    line for line in response.iter_lines() if line.startswith("id: ")
                )
                cursor = int(first[4:])
                self.assertEqual(client.get(f"/api/runs/{key}").status_code, 404)
            resumed = client.get(url, headers={"Last-Event-ID": str(cursor)})
            ids = [
                int(line[4:])
                for line in resumed.text.splitlines()
                if line.startswith("id: ")
            ]
            self.assertEqual(ids, sorted(set(ids)))
            self.assertTrue(all(seq > cursor for seq in ids))
            events = [
                json.loads(line[6:])
                for line in resumed.text.splitlines()
                if line.startswith("data: ")
            ]
            self.assertEqual(events[-1]["state"], "done")
            self.assertIn("Qdrant", {e["actor"] for e in events})
            self.assertIn("MCP", {e["actor"] for e in events})
            self.assertEqual(client.get(f"/api/runs/{key}").status_code, 200)

    def test_error_and_interrupted_run(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "ACTIVITY_DB": str(Path(tmp) / "events.db"),
                    "LAB_DB": str(Path(tmp) / "reports.db"),
                },
            ),
        ):
            activity.init()
            activity.begin("interrupted", "Бриф")
            with (
                TestClient(web.app) as client,
                patch.object(
                    web.workflow,
                    "ainvoke",
                    new=AsyncMock(side_effect=RuntimeError("test")),
                ),
            ):
                self.assertEqual(activity.status("interrupted"), "failed")
                response = client.post(
                    "/start",
                    data={"mode": "demo", "policy": "baseline", "watch": "true"},
                    follow_redirects=False,
                )
                key = response.headers["location"].split("/")[2]
                self.assertEqual(activity.status(key), "failed")
                self.assertEqual(client.get(f"/runs/{key}").status_code, 404)
                self.assertIn(
                    '"state": "failed"', client.get(f"/api/runs/{key}/events").text
                )
