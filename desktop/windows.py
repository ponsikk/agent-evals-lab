"""Windows WebView2 host for the local Docker Compose application."""

import ctypes
import html
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

import webview

TITLE = "Agent Evals Lab"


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


def start_stack() -> str:
    root = repository()
    try:
        docker(root, "info", "--format", "{{.ServerVersion}}", timeout=20)
    except RuntimeError:
        docker(root, "desktop", "start", timeout=180)
    docker(root, "compose", "up", "--build", "-d", "--wait", timeout=1200)
    binding = docker(root, "compose", "port", "web", "8000")
    host, _, port = binding.rpartition(":")
    if host != "127.0.0.1" or not port.isdigit() or not 0 < int(port) < 65536:
        raise RuntimeError("Compose должен опубликовать web на 127.0.0.1.")
    url = "http://" + binding
    loopback = build_opener(ProxyHandler({}))
    with loopback.open(url + "/health", timeout=10) as response:
        if json.load(response).get("status") != "ok":
            raise RuntimeError("Сервис не прошёл проверку готовности.")
    return url


def page(title, detail):
    return f"""<!doctype html><html lang="ru"><meta charset="utf-8"><style>
    body{{background:#101816;color:#e5ede9;font:16px/1.5 'Segoe UI',sans-serif;margin:9%}}
    h1{{font-size:32px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}}
    </style><h1>{html.escape(title)}</h1><pre>{html.escape(detail)}</pre></html>"""


def connect(window):
    try:
        url = start_stack()
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        window.load_html(
            page(
                "Не удалось открыть стенд",
                "Проверьте Docker Desktop и перезапустите приложение.\n\n" + str(exc),
            )
        )
        return
    window.load_url(url)


def main():
    webview.settings["ALLOW_DOWNLOADS"] = True
    window = webview.create_window(
        TITLE,
        html=page(
            "Запускаем лабораторию",
            "Docker готовит сервисы. При первом запуске загружаются образы.",
        ),
        width=1200,
        height=840,
        min_size=(680, 500),
        background_color="#101816",
        text_select=True,
    )
    try:
        webview.start(
            connect,
            window,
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


if __name__ == "__main__":
    main()
