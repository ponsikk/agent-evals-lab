"""Interactive Windows acceptance test using the installed WebView2 engine."""

import sys
import time
from pathlib import Path
from threading import Event

import webview

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "desktop"))
from windows import connect, page


def check_window():
    failures = []
    complete = Event()
    window = webview.create_window(
        "Agent Evals Lab · smoke",
        html=page("Проверка", "Запуск стенда"),
        width=960,
        height=720,
    )

    def test():
        try:
            connect(window)

            def until(expression, timeout=60):
                end = time.monotonic() + timeout
                while time.monotonic() < end:
                    if window.evaluate_js(expression):
                        return
                    time.sleep(0.25)
                raise RuntimeError("WebView2 timed out: " + expression)

            until("!!document.querySelector('form[action=\"/start\"]')")
            window.evaluate_js(
                "document.querySelector('#mode').value='demo'; document.querySelector('#mode').dispatchEvent(new Event('change')); true"
            )
            window.evaluate_js(
                "document.querySelector('form[action=\"/start\"]').requestSubmit(); true"
            )
            until(
                "location.pathname.endsWith('/activity') && document.querySelector('#timeline li') !== null"
            )
            until("!document.querySelector('#report-link').hidden")
            assert window.evaluate_js(
                "document.querySelector('#timeline').innerText.includes('get_rate_card')"
            )
            window.evaluate_js("document.querySelector('#report-link').click(); true")
            until(
                "location.pathname.startsWith('/runs/') && !!document.querySelector('a[href$=\"/audit.md\"]')"
            )
            assert window.evaluate_js(
                "document.body.innerText.includes('18000') && document.body.innerText.includes('PASS')"
            )
            assert window.evaluate_js(
                "!!document.querySelector('a[href$=\"/spec.md\"]')"
            )
            report_url = window.get_current_url()
            window.evaluate_js(
                """document.querySelector('a[href="/docs"]').click(); true"""
            )
            until(
                "location.pathname === '/docs' && !!document.querySelector('#return-to-lab')"
            )
            window.evaluate_js("document.querySelector('#return-to-lab').click(); true")
            until(
                "location.pathname.startsWith('/runs/') && !!document.querySelector('h1')"
            )
            assert window.get_current_url() == report_url
            print(
                "PASS: Windows WebView2 submitted the staged demo and rendered its estimate, checks and report links.",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 -- re-raised after the GUI loop exits
            failures.append(exc)
        finally:
            complete.set()
            window.destroy()

    webview.start(test, gui="edgechromium")
    if failures:
        raise failures[0]
    if not complete.is_set():
        raise RuntimeError("Window closed before the test finished.")


if __name__ == "__main__":
    check_window()
