"""HTTP API (FastAPI TestClient with real lifespan) and CLI exit-code contract."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evallab import cli
from evallab.api.app import create_app
from evallab.config import Settings
from evallab.domain.models import Split


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as c:
        yield c


def _run(client: TestClient, config_id: str, split: str = "dev") -> str:
    resp = client.post("/eval-runs", json={"config_id": config_id, "split": split})
    assert resp.status_code == 202, resp.text
    run_id = resp.json()["run_id"]
    client.app.state.jobs.wait(run_id, timeout=60)  # type: ignore[attr-defined]
    return run_id


class TestAPI:
    def test_probes_and_system(self, client: TestClient) -> None:
        assert client.get("/healthz").json() == {"status": "ok"}
        ready = client.get("/readyz")
        assert ready.status_code == 200 and ready.json()["checks"] == {
            "dataset": "ok",
            "store": "ok",
            "configs": "ok",
        }
        system = client.get("/system").json()
        assert system["default_mode"] == "fixture" and system["live_enabled"] is False
        assert system["hosted_tracing"] == "disabled"

    def test_datasets_and_configs(self, client: TestClient) -> None:
        ds = client.get("/datasets").json()[0]
        assert ds["counts"]["dev"]["total"] == 50 and "fictional" in ds["fictional_notice"].lower()
        rows = client.get(
            "/datasets/quillstone-help/examples", params={"split": "holdout", "slice": "unsupported"}
        )
        assert len(rows.json()) == 6
        assert client.get("/datasets/other/examples").status_code == 404
        configs = {c["id"]: c for c in client.get("/configs").json()}
        assert (
            configs["live-candidate"]["mode"] == "live" and configs["fixture-baseline"]["mode"] == "fixture"
        )
        detail = client.get("/configs/fixture-baseline").json()
        assert "qa_v1" in detail["prompts"] and len(detail["config_hash"]) == 64

    def test_run_lifecycle_compare_gate_and_report(self, client: TestClient) -> None:
        base = _run(client, "fixture-baseline")
        bad = _run(client, "fixture-candidate-regressed")
        detail = client.get(f"/eval-runs/{base}").json()
        assert detail["status"] == "succeeded" and detail["n_completed"] == 50
        assert detail["metrics"]["overall"]["schema_validity"]["denominator"] == 50

        failed_only = client.get(f"/eval-runs/{bad}/results", params={"only_failed": True}).json()
        assert failed_only and all(not r["scores"]["passed"] for r in failed_only)

        cmp = client.get("/comparisons", params={"baseline": base, "candidate": bad}).json()
        assert cmp["gate"]["passed"] is False
        assert cmp["comparison"]["change_counts"]["regressed"] > 0
        assert "FIXTURE" in cmp["comparison"]["mode_note"]

        md = client.get(f"/reports/{base}")
        assert md.headers["content-type"].startswith("text/markdown") and "| schema_validity |" in md.text
        assert client.get(f"/reports/{base}", params={"format": "json"}).json()["manifest"]["run_id"] == base
        assert any(r["run_id"] == base for r in client.get("/eval-runs").json())

    def test_error_envelope_and_validation(self, client: TestClient) -> None:
        r = client.post("/eval-runs", json={"config_id": "fixture-baseline", "split": "train"})
        assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"
        r = client.post("/eval-runs", json={"config_id": "live-candidate", "split": "dev", "limit": 2})
        assert r.status_code == 422 and "EVALLAB_LIVE_ENABLED" in r.json()["error"]["message"]
        r = client.post("/eval-runs", json={"config_id": "does-not-exist"})
        assert r.status_code == 422 and r.json()["error"]["code"] == "run_rejected"
        r = client.post("/eval-runs", json={"config_id": "fixture-baseline", "unexpected": 1})
        assert r.status_code == 422
        assert client.get("/eval-runs/not-a-run").json()["error"]["code"] == "not_found"
        assert client.get("/comparisons", params={"baseline": "x", "candidate": "y"}).status_code == 404

    def test_incompatible_comparison_is_409(self, client: TestClient) -> None:
        dev = _run(client, "fixture-baseline", "dev")
        hold = _run(client, "fixture-baseline", "holdout")
        r = client.get("/comparisons", params={"baseline": dev, "candidate": hold})
        assert r.status_code == 409 and r.json()["error"]["code"] == "incompatible_runs"

    def test_judge_calibration_endpoint(self, client: TestClient) -> None:
        body = client.get("/judge/calibration").json()
        assert body["n_items"] == 16 and body["judge_model"] == "fixture-groundedness-judge-v1"

    def test_interrupted_runs_marked_failed_on_restart(self, settings: Settings) -> None:
        # A run that was queued when the server stopped must not stay "queued" forever.
        with TestClient(create_app(settings)) as c:
            prepared = c.app.state.wb.runner.prepare("fixture-baseline", Split.DEV)
        with TestClient(create_app(settings)) as c:
            row = c.get(f"/eval-runs/{prepared.manifest.run_id}").json()
            assert row["status"] == "failed" and "interrupted" in row["error"]


class TestCLI:
    def _env(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("EVALLAB_RUNTIME_DIR", str(tmp_path / "runtime"))

    def test_demo_and_gate_exit_codes(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        self._env(monkeypatch, tmp_path)
        assert cli.main(["demo"]) == 0
        out = capsys.readouterr().out
        assert "as designed" in out
        gate_json = tmp_path / "runtime" / "reports" / "gate-dev-fixture-candidate-regressed.json"
        report = json.loads(gate_json.read_text())
        assert report["passed"] is False and report["candidate_run_id"]

        base, cand = report["baseline_run_id"], report["candidate_run_id"]
        assert cli.main(["gate", base, cand, "--json", str(tmp_path / "g.json")]) == 1
        improved = json.loads(
            (tmp_path / "runtime" / "reports" / "gate-dev-fixture-candidate-improved.json").read_text()
        )
        assert cli.main(["gate", base, improved["candidate_run_id"]]) == 0
        assert cli.main(["compare", base, cand]) == 0
        assert cli.main(["report", base]) == 0
        assert cli.main(["runs"]) == 0

    def test_usage_errors_exit_2(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self._env(monkeypatch, tmp_path)
        assert cli.main(["evaluate", "--config", "nope", "--quiet"]) == 2
        assert cli.main(["evaluate", "--config", "live-baseline", "--limit", "2", "--quiet"]) == 2
        assert cli.main(["gate", "bad-id", "other-bad-id"]) == 2
        assert cli.main(["calibrate-judge", "--provider", "anthropic"]) == 2

    def test_seed_check_and_calibration(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self._env(monkeypatch, tmp_path)
        assert cli.main(["seed", "--check"]) == 0
        assert cli.main(["calibrate-judge", "--json", str(tmp_path / "cal.json")]) == 0
        assert json.loads((tmp_path / "cal.json").read_text())["n_scored"] == 16
        assert cli.main(["configs"]) == 0

    def test_seed_writes_regenerated_dataset(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("EVALLAB_DATA_DIR", str(tmp_path / "data"))
        assert cli.main(["seed"]) == 0
        assert (tmp_path / "data" / "quillstone-help" / "v1" / "manifest.json").is_file()
