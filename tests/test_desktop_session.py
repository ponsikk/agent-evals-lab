import asyncio
import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.responses import RedirectResponse

from lab import desktop_session, estimator


class DesktopCancellation(unittest.IsolatedAsyncioTestCase):
    async def test_close_cancels_only_its_own_background_run(self):
        app = FastAPI()
        app.include_router(desktop_session.router)
        app.add_middleware(desktop_session.CancelDesktopRuns)
        active = {uuid4().hex: asyncio.Event(), uuid4().hex: asyncio.Event()}
        tokens = list(active)
        cancelled = []

        async def run(token):
            active[token].set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.append(token)
                raise

        @app.post("/start")
        async def start(request: Request, background: BackgroundTasks):
            background.add_task(run, request.cookies[desktop_session.COOKIE])
            return RedirectResponse("/", status_code=303)

        async with (
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as first,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as second,
        ):
            await first.get(f"/desktop/open/{tokens[0]}")
            await second.get(f"/desktop/open/{tokens[1]}")
            tasks = [
                asyncio.create_task(client.post("/start")) for client in (first, second)
            ]
            try:
                await asyncio.wait_for(
                    asyncio.gather(*(e.wait() for e in active.values())), 2
                )
                self.assertEqual(
                    (await first.post(f"/desktop/close/{tokens[0]}")).status_code, 204
                )
                self.assertEqual((await asyncio.wait_for(tasks[0], 2)).status_code, 303)
                self.assertEqual(cancelled, [tokens[0]])
                self.assertFalse(tasks[1].done())
                self.assertEqual((await first.post("/start")).status_code, 409)
            finally:
                for client, token in zip((first, second), tokens, strict=True):
                    await client.post(f"/desktop/close/{token}")
                await asyncio.gather(*tasks, return_exceptions=True)

    async def test_estimator_cancels_model_wait_on_disconnect(self):
        cancelled = asyncio.Event()
        started = asyncio.Event()

        async def estimate(data, context_id):
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        async def receive():
            await started.wait()
            return {"type": "http.disconnect"}

        request = Request({"type": "http"}, receive=receive)
        data = {
            "method": "message/send",
            "params": {"message": {"parts": [{"data": {}}]}},
        }
        with (
            patch.object(Request, "json", return_value=data),
            patch.object(estimator.EstimateInput, "model_validate"),
            patch.object(estimator, "estimate", side_effect=estimate),
        ):
            response = await asyncio.wait_for(estimator.rpc(request), 2)
        self.assertEqual(response.status_code, 499)
        self.assertTrue(cancelled.is_set())
