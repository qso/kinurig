"""Exercise a local imported package in the official browser runtime."""

import hashlib
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import sync_playwright

from ..pipeline import TARGETS, job_lock, read_job, write_json
from .runtime import ASSETS


class _Assets(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def audit_model(root):
    with job_lock(root):
        state = read_job(root)
        folder = root / TARGETS["web"]
        with ThreadingHTTPServer(("127.0.0.1", 0), partial(_Assets, directory=folder)) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                with sync_playwright() as pw:
                    options = {"args": ["--enable-unsafe-swiftshader"]}
                    try:
                        browser = pw.chromium.launch(channel="chrome", **options)
                    except PlaywrightError:
                        browser = pw.chromium.launch(**options)
                    page = browser.new_page(viewport={"width": 900, "height": 750})
                    page.goto(f"http://127.0.0.1:{server.server_port}/index.html")
                    page.locator('canvas[data-ready="yes"]').wait_for(timeout=90_000)
                    report = page.evaluate((ASSETS / "probe.js").read_text())
                    browser.close()
            finally:
                server.shutdown()
                worker.join()
        with (folder / "model/character.moc3").open("rb") as file:
            report["moc_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
        issues = [] if report["visible_drawables"] else ["原生模型缺少可见网格"]
        report["passed"] = not issues
        qa = root / "qa"
        qa.mkdir(exist_ok=True)
        write_json(qa / "cubism-runtime.json", report)
        state["qa"] = {"passed": not issues, "issues": issues}
        state["artifacts"]["原包原生运行实测"] = "qa/cubism-runtime.json"
        write_json(root / "job.json", state)
        return state
