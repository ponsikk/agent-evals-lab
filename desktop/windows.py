"""Windows WebView2 host for the local Docker Compose application."""

import ctypes
import html
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

import webview

TITLE = "Agent Evals Lab"
LAB_IMAGE = "agent-evals-lab:local"


def repository() -> Path:
    location = (
        Path(sys.executable if getattr(sys, "frozen", False) else __file__)
        .resolve()
        .parent
    )
    for directory in (location, location.parent):
        if (directory / "compose.yaml").is_file() and (directory / "lab").is_dir():
            return directory
    raise RuntimeError(
        "Поместите приложение рядом с compose.yaml и папкой lab или распакуйте весь архив."
    )


def docker(root: Path, *args: str, timeout: int = 120) -> str:
    result = subprocess.run(
        ["docker", *args],
        cwd=root,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=subprocess.CREATE_NO_WINDOW,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            result.stdout[-2500:].strip() or "Docker завершился с ошибкой."
        )
    return result.stdout.strip()


def start_stack(progress) -> str:
    root = repository()

    def stage(title, detail, *args, timeout):
        progress(title, detail)
        try:
            return docker(root, *args, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            output = (exc.output or b"").decode("utf-8", errors="replace")
            raise RuntimeError(
                f"{title}: превышен лимит ожидания ({timeout} с).\n{output[-2500:].strip()}"
            ) from exc
        except (OSError, RuntimeError) as exc:
            raise RuntimeError(f"{title}\n{exc}") from exc

    try:
        stage(
            "Проверяем Docker",
            "Проверяем, отвечает ли Docker Desktop.",
            "info", "--format", "{{.ServerVersion}}", timeout=20,
        )
    except RuntimeError:
        stage(
            "Запускаем Docker Desktop",
            "Ждём запуска Docker Engine.",
            "desktop", "start", timeout=180,
        )
    local_image = stage(
        "Проверяем локальный образ",
        "Ищем готовый образ лаборатории в Docker.",
        "image", "ls", "--quiet", "--filter", f"reference={LAB_IMAGE}", timeout=20,
    )
    if not local_image:
        stage(
            "Готовим образ лаборатории",
            "Docker собирает образ и при необходимости скачивает базовые образы и зависимости.",
            "compose", "build", "--provenance=false", "web", timeout=1200,
        )
    stage(
        "Ждём готовности сервисов",
        "Compose запускает Qdrant, сметчик и веб-приложение, затем проверяет их состояние.",
        "compose", "up", "--no-build", "-d", "--wait", "--wait-timeout", "180",
        timeout=240,
    )
    binding = stage(
        "Открываем лабораторию",
        "Проверяем опубликованный локальный адрес.",
        "compose", "port", "web", "8000", timeout=20,
    )
    host, _, port = binding.rpartition(":")
    if host != "127.0.0.1" or not port.isdigit() or not 0 < int(port) < 65536:
        raise RuntimeError("Compose должен опубликовать web на 127.0.0.1.")
    url = "http://" + binding
    loopback = build_opener(ProxyHandler({}))
    with loopback.open(url + "/health", timeout=10) as response:
        if json.load(response).get("status") != "ok":
            raise RuntimeError("Сервис не прошёл проверку готовности.")
    return url


def page(title, detail, *, loading=False):
    timer = """<p id="elapsed"></p><script>
    const started = performance.now();
    setInterval(() => {
        document.getElementById("elapsed").textContent =
            "Время запуска: " + Math.floor((performance.now() - started) / 1000) + " с";
    }, 1000);
    </script>""" if loading else ""
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8"><style>
    body{{background:#101816;color:#e5ede9;font:16px/1.5 'Segoe UI',sans-serif;margin:9%}}
    h1{{font-size:32px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}}
    </style><main aria-live="polite"><h1 id="stage">{html.escape(title)}</h1>
    <pre id="detail">{html.escape(detail)}</pre></main>{timer}</html>"""


def connect(window, session=None):
    def progress(title, detail):
        window.evaluate_js(
            'document.getElementById("stage").textContent = ' + json.dumps(title)
            + '; document.getElementById("detail").textContent = ' + json.dumps(detail)
        )

    try:
        url = start_stack(progress)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        window.load_html(
            page(
                "Не удалось открыть стенд",
                str(exc),
            )
        )
        return
    if session is not None:
        session["url"] = url
        url += "/desktop/open/" + session["id"]
    window.load_url(url)


def main():
    webview.settings["ALLOW_DOWNLOADS"] = True
    window = webview.create_window(
        TITLE,
        html=page(
            "Запускаем лабораторию",
            "Проверяем окружение.",
            loading=True,
        ),
        width=1200,
        height=840,
        min_size=(680, 500),
        background_color="#101816",
        text_select=True,
    )
    session = {"id": uuid4().hex}

    def stop_runs():
        url = session.get("url")
        if not url:
            return
        try:
            request = Request(url + "/desktop/close/" + session["id"], method="POST")
            with build_opener(ProxyHandler({})).open(request, timeout=3):
                session.pop("url", None)
        except OSError:
            return

    window.events.closing += stop_runs
    try:
        webview.start(
            connect,
            (window, session),
            gui="edgechromium",
            private_mode=False,
            storage_path=str(
                Path(os.environ["LOCALAPPDATA"]) / "AgentEvalsLab" / "WebView"
            ),
        )
    except Exception as exc:
        ctypes.windll.user32.MessageBoxW(
            0,
            "Проверьте установку Microsoft Edge WebView2 Runtime.\n" + str(exc),
            TITLE,
            0x10,
        )
        raise
    finally:
        stop_runs()


if __name__ == "__main__":
    main()
