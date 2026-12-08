"""Exercise the same local HTTP and standalone file entry points used by a researcher."""

import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

import pytest


def test_chrome_live_and_file(tmp_path):
    pw = pytest.importorskip("playwright.sync_api")
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        candidate = (
            Path(os.environ.get("ProgramFiles", "."))
            / "Google/Chrome/Application/chrome.exe"
        )
        if not candidate.exists():
            pytest.skip("system Chromium unavailable")
        chrome = str(candidate)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "sonapse_oneiris", "dashboard", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        for _ in range(100):
            try:
                with urlopen(base + "/state", timeout=0.2):
                    break
            except OSError:
                time.sleep(0.15)
        with pw.sync_playwright() as driver:
            browser = driver.chromium.launch(executable_path=chrome)
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.goto(base)
            page.wait_for_function(
                "document.getElementById('checkpointInfo').textContent.includes('parameters')"
            )
            page.locator("#step").click()
            page.wait_for_function(
                "document.getElementById('tick').textContent.includes('0001')"
            )
            page.locator('[data-tab="instruments"]').click()
            page.locator("#editRow").fill("0.1,0.2,0,0,0.02,0")
            page.locator("#editMemory").click()
            page.wait_for_function(
                "document.getElementById('status').textContent.includes('derived memory')"
            )
            before = page.request.get(base + "/state").json()
            snapshot = page.request.get(base + "/snapshot").json()
            assert before["archive"][-1]["source"] == "imagined"
            assert page.request.post(base + "/reset", data={}).ok
            restored = page.request.post(base + "/snapshot", data=snapshot)
            assert restored.ok and restored.json() == before
            page.locator('[data-tab="bench"]').click()
            assert "position_mse" in page.locator("#records").inner_text()
            page.locator('[data-tab="arena"]').click()
            page.wait_for_selector("#arenaStep:enabled")
            page.locator("#arenaStep").click()
            page.wait_for_function("arenaTick.textContent === 'Tick 1 / 96'")
            paired = page.request.get(base + "/arena/state").json()
            assert len(paired["branches"]["path"]) == 4
            assert set(paired["history"][0]) == {"reactive", "planner"}
            stale = dict(run_id=paired["run_id"], tick=0)
            assert page.request.post(base + "/arena/step", data=stale).status == 409
            page.locator("#arenaMode").select_option("forecast")
            page.locator("#arenaDepth").select_option("2")
            page.locator("#arenaNew").click()
            page.wait_for_function("arenaTick.textContent === 'Tick 0 / 96'")
            page.locator("#arenaAction").select_option("2")
            page.locator("#arenaRun").click()
            page.wait_for_function("parseInt(arenaTick.textContent.split(' ')[1]) >= 3")
            page.locator("#arenaRun").click()
            page.wait_for_selector("#arenaNew:enabled")
            assert page.locator("#arenaMetric").input_value() == "calibration"
            assert "persistence" in page.locator("#arenaMetrics").inner_text()
            with page.expect_download() as saved:
                page.locator("#arenaSave").click()
            file = tmp_path / "arena.json"
            saved.value.save_as(file)
            receipt = page.request.get(base + "/arena/receipt").json()
            page.locator("#arenaNew").click()
            page.wait_for_function("arenaTick.textContent === 'Tick 0 / 96'")
            page.locator("#arenaFile").set_input_files(file)
            page.wait_for_function("arenaStatus.textContent.includes('Verified')")
            assert page.request.get(base + "/arena/receipt").json() == receipt
            assert page.request.get(base + "/state").json() == before
            assert page.request.get(base + "/snapshot").json() == snapshot
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.goto(Path("web/index.html").resolve().as_uri())
            page.wait_for_selector("#chips button")
            assert page.locator('[data-tab="arena"]').is_disabled()
            page.locator("#step").click()
            assert "0001" in page.locator("#tick").inner_text()
            assert not errors
            browser.close()
    finally:
        proc.terminate()
        proc.wait(timeout=15)
