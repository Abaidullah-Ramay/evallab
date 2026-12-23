"""Browser smoke test: real API + real Streamlit UI driven by the locally installed Google Chrome.

Flow (fixture mode): open Overview → run the guided demo → Compare & gate shows a FAIL for the
regressed candidate with per-example differences → switch the candidate to the improved run →
gate PASS → Runs page per-example detail → narrow (mobile-width) layout. Screenshots are saved
to docs/screenshots/ only when run with --screenshots.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

from playwright.sync_api import Page, expect, sync_playwright

from _procs import ROOT, api_cmd, service

HOST = "127.0.0.1"
API_PORT = int(os.environ.get("EVALLAB_API_PORT", "8109"))
UI_PORT = int(os.environ.get("EVALLAB_UI_PORT", "8509"))
UI = f"http://{HOST}:{UI_PORT}"
SHOTS = ROOT / "docs" / "screenshots"


def shot(page: Page, name: str, enabled: bool) -> None:
    if enabled:
        SHOTS.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(SHOTS / f"{name}.png"), full_page=True)
        print(f"  screenshot docs/screenshots/{name}.png")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--screenshots", action="store_true")
    args = parser.parse_args()

    runtime = ROOT / "runtime" / "smoke-ui"
    shutil.rmtree(runtime, ignore_errors=True)
    api_env = {"EVALLAB_RUNTIME_DIR": str(runtime), "EVALLAB_LIVE_ENABLED": "false"}
    ui_env = {"EVALLAB_API_URL": f"http://{HOST}:{API_PORT}"}
    ui_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.address",
        HOST,
        "--server.port",
        str(UI_PORT),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]

    with (
        service(
            api_cmd(HOST, API_PORT), api_env, ROOT, f"http://{HOST}:{API_PORT}/healthz", "smoke-ui-api.log"
        ),
        service(ui_cmd, ui_env, ROOT / "ui", f"{UI}/_stcore/health", "smoke-ui-streamlit.log"),
        sync_playwright() as pw,
    ):
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1300})

        page.goto(UI)
        # First load is cold (pandas/altair imports); the default page is served at "/".
        expect(page.get_by_text("Quillstone Help Center — evaluation workbench")).to_be_visible(
            timeout=90_000
        )
        expect(page.get_by_text("Fixture mode only")).to_be_visible()
        page.get_by_role("button", name="Run fixture demo").click()
        expect(page.get_by_text("Demo runs finished")).to_be_visible(timeout=120_000)
        page.wait_for_timeout(1500)
        print("overview: guided demo finished")
        shot(page, "overview", args.screenshots)

        page.get_by_role("link", name="Compare & gate").click()
        expect(page.get_by_text("FAIL — blocked by")).to_be_visible(timeout=30_000)
        expect(page.get_by_text("Both runs are FIXTURE")).to_be_visible()
        expect(page.locator("[data-testid='stVegaLiteChart']").first).to_be_visible(timeout=30_000)
        expect(page.locator("[data-testid='stDataFrame']").first).to_be_visible(timeout=30_000)
        page.wait_for_timeout(1500)  # let canvas-rendered tables paint before capturing
        print("compare: regressed candidate blocked by the gate")
        shot(page, "compare-gate-fail", args.screenshots)

        page.get_by_role("tab", name="Per-example differences").click()
        expect(page.get_by_text("Side-by-side")).to_be_visible()
        page.get_by_role("tab", name="Gate checks").click()
        expect(page.get_by_text("schema_validity").first).to_be_visible()

        # Switch the candidate to the improved run (first option = newest run).
        page.get_by_label("Candidate run").click()
        page.get_by_role("option", name="fixture-candidate-improved").first.click()
        expect(page.get_by_text("PASS — candidate may ship")).to_be_visible(timeout=30_000)
        page.get_by_role("tab", name="Metrics").click()
        expect(page.locator("[data-testid='stVegaLiteChart']").first).to_be_visible(timeout=30_000)
        page.wait_for_timeout(1500)
        print("compare: improved candidate passes the gate")
        shot(page, "compare-gate-pass", args.screenshots)

        page.get_by_role("link", name="Runs").click()
        expect(page.get_by_text("Inspect run")).to_be_visible(timeout=30_000)
        page.get_by_role("tab", name="Per-example results").click()
        expect(page.get_by_text("Trace (local spans)")).to_be_visible()
        page.wait_for_timeout(1500)
        print("runs: per-example detail with local trace spans")
        shot(page, "runs-detail", args.screenshots)

        narrow = browser.new_page(viewport={"width": 420, "height": 900})
        narrow.goto(f"{UI}/compare")
        expect(narrow.get_by_text("Compare & gate").first).to_be_visible(timeout=30_000)
        # Fresh session default: newest baseline run vs newest candidate (the improved one).
        expect(narrow.get_by_text("PASS — candidate may ship")).to_be_visible(timeout=30_000)
        narrow.wait_for_timeout(1500)
        print("narrow layout: compare page renders at 420px")
        shot(narrow, "compare-narrow", args.screenshots)
        browser.close()
    print("UI smoke: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
