"""HTTP smoke test against a real API process (fixture mode, isolated runtime dir).

Starts uvicorn on loopback, runs the three fixture configs on dev, checks the gate outcomes
and the report endpoint, then stops the server. Exit 0 only if every check holds.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import urllib.error
import urllib.request
from typing import Any

from _procs import ROOT, api_cmd, service

HOST = "127.0.0.1"
PORT = int(os.environ.get("EVALLAB_API_PORT", "8109"))
BASE = f"http://{HOST}:{PORT}"


def req(method: str, path: str, body: dict[str, Any] | None = None) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(
        BASE + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(r, timeout=30) as resp:
        raw = resp.read().decode()
        return json.loads(raw) if resp.headers.get_content_type() == "application/json" else raw


def run(config_id: str) -> str:
    run_id = req("POST", "/eval-runs", {"config_id": config_id, "split": "dev"})["run_id"]
    for _ in range(300):
        detail = req("GET", f"/eval-runs/{run_id}")
        if detail["status"] in ("succeeded", "incomplete", "failed"):
            assert detail["status"] == "succeeded", detail
            return run_id
        time.sleep(0.2)
    raise RuntimeError(f"{run_id} did not finish")


def main() -> int:
    runtime = ROOT / "runtime" / "smoke-api"
    shutil.rmtree(runtime, ignore_errors=True)
    env = {"EVALLAB_RUNTIME_DIR": str(runtime), "EVALLAB_LIVE_ENABLED": "false"}
    with service(api_cmd(HOST, PORT), env, ROOT, f"{BASE}/healthz", "smoke-api.log"):
        ready = req("GET", "/readyz")
        print("readyz:", ready)
        assert ready["status"] == "ready"
        base, bad, good = (
            run(c) for c in ("fixture-baseline", "fixture-candidate-regressed", "fixture-candidate-improved")
        )
        g_bad = req("GET", f"/comparisons?baseline={base}&candidate={bad}")["gate"]
        g_good = req("GET", f"/comparisons?baseline={base}&candidate={good}")["gate"]
        print(
            "regressed gate:",
            "PASS" if g_bad["passed"] else "FAIL",
            [c["id"] for c in g_bad["checks"] if not c["passed"]],
        )
        print("improved gate: ", "PASS" if g_good["passed"] else "FAIL")
        assert not g_bad["passed"] and g_good["passed"]
        report = req("GET", f"/reports/{base}")
        assert "| schema_validity |" in report
        try:
            req("POST", "/eval-runs", {"config_id": "live-candidate", "split": "dev", "limit": 2})
            raise AssertionError("live run should be rejected while live mode is disabled")
        except urllib.error.HTTPError as exc:
            assert exc.code == 422
            print("live run rejected as expected:", json.loads(exc.read())["error"]["message"][:80])
    print("API smoke: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
