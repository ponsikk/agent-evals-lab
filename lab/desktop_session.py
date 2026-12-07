"""Tie local runs to the lifetime of the Windows window that started them."""

import asyncio
from uuid import UUID

from fastapi import APIRouter, Response
from fastapi.responses import PlainTextResponse, RedirectResponse
from starlette.requests import Request

COOKIE = "agent_lab_desktop"
router = APIRouter(prefix="/desktop")
sessions: dict[str, set[asyncio.Task]] = {}


@router.get("/open/{session_id}", include_in_schema=False)
async def open_session(session_id: UUID):
    token = session_id.hex
    sessions.setdefault(token, set())
    response = RedirectResponse("/", status_code=303)
    response.set_cookie(COOKIE, token, httponly=True, samesite="strict")
    response.headers["Cache-Control"] = "no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@router.post("/close/{session_id}", include_in_schema=False)
async def close_session(session_id: UUID):
    tasks = sessions.pop(session_id.hex, ())
    for task in tasks:
        task.cancel()
    return Response(status_code=204)


class CancelDesktopRuns:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].startswith("/desktop/")
        ):
            await self.app(scope, receive, send)
            return
        token = Request(scope).cookies.get(COOKIE)
        if not token:
            await self.app(scope, receive, send)
            return
        tasks = sessions.get(token)
        if tasks is None:
            response = PlainTextResponse(
                "Сеанс десктопа завершён. Откройте окно заново.", status_code=409
            )
            await response(scope, receive, send)
            return

        started = False

        async def tracked_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        task = asyncio.create_task(self.app(scope, receive, tracked_send))
        tasks.add(task)
        try:
            await task
        except asyncio.CancelledError:
            if token in sessions:
                raise
            if not started:
                response = PlainTextResponse(
                    "Выполнение остановлено при закрытии окна.", status_code=499
                )
                await response(scope, receive, send)
        finally:
            tasks.discard(task)
