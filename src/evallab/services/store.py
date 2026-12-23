"""Run persistence: a SQLite index for listing/status plus immutable JSONL artifacts per run.

Layout under ``runtime/`` (git-ignored)::

    evallab.sqlite                 index: status, progress, headline metrics
    runs/<run_id>/manifest.json    provenance (config, hashes, dataset ref, status)
    runs/<run_id>/results.jsonl    one redacted ExampleResult per line
    runs/<run_id>/metrics.json     aggregate RunMetrics

Artifacts are written into ``<run_id>.tmp`` and atomically renamed, so a reader never sees a
half-written run, and an existing run directory is never overwritten (immutability).
SQLite connections are short-lived and serialized with a lock because job threads update
progress concurrently with API reads.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from evallab.domain.metrics import RunMetrics
from evallab.domain.models import ExampleResult, RunManifest, RunStatus

RUN_ID = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[a-z0-9_-]{1,40}-[0-9a-f]{6}$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    mode TEXT NOT NULL,
    config_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    dataset_id TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    dataset_sha256 TEXT NOT NULL,
    split TEXT NOT NULL,
    n_examples INTEGER NOT NULL,
    n_completed INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    headline TEXT
);
CREATE INDEX IF NOT EXISTS runs_created ON runs(created_at);
"""


class RunNotFound(LookupError):
    pass


class StoreError(RuntimeError):
    pass


def validate_run_id(run_id: str) -> str:
    """Reject anything that is not a well-formed run id (prevents path traversal)."""
    if not RUN_ID.match(run_id):
        raise RunNotFound(f"invalid run id {run_id!r}")
    return run_id


class RunStore:
    def __init__(self, runtime_dir: Path) -> None:
        self.runtime_dir = runtime_dir
        self.runs_dir = runtime_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = runtime_dir / "evallab.sqlite"
        self._lock = threading.Lock()
        with self._conn() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self._db_path, timeout=10)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    # ---------------------------------------------------------------- index

    def create(self, manifest: RunManifest) -> None:
        with self._conn() as conn:
            try:
                conn.execute(
                    "INSERT INTO runs (run_id, created_at, status, mode, config_id, config_hash, dataset_id,"
                    " dataset_version, dataset_sha256, split, n_examples) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        manifest.run_id,
                        manifest.created_at,
                        manifest.status,
                        manifest.mode,
                        manifest.config_id,
                        manifest.config_hash,
                        manifest.dataset.dataset_id,
                        manifest.dataset.version,
                        manifest.dataset.sha256,
                        manifest.dataset.split.value,
                        manifest.n_examples,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise StoreError(f"run {manifest.run_id} already exists") from exc

    def update_status(
        self, run_id: str, status: RunStatus, *, n_completed: int | None = None, error: str | None = None
    ) -> None:
        with self._conn() as conn:
            if n_completed is None:
                conn.execute(
                    "UPDATE runs SET status=?, error=COALESCE(?, error) WHERE run_id=?",
                    (status, error, run_id),
                )
            else:
                conn.execute(
                    "UPDATE runs SET status=?, n_completed=?, error=COALESCE(?, error) WHERE run_id=?",
                    (status, n_completed, error, run_id),
                )

    def list_runs(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM runs ORDER BY rowid DESC LIMIT ?", (limit,))
            out = []
            for row in rows:
                item = dict(row)
                item["headline"] = json.loads(item["headline"]) if item["headline"] else None
                out.append(item)
            return out

    def get_row(self, run_id: str) -> dict[str, Any]:
        validate_run_id(run_id)
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFound(f"run {run_id} not found")
        item = dict(row)
        item["headline"] = json.loads(item["headline"]) if item["headline"] else None
        return item

    def holdout_runs_for(self, config_hash: str) -> int:
        """How often this exact config has already been scored on holdout (leakage signal)."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM runs WHERE config_hash=? AND split='holdout'"
                " AND status IN ('succeeded','incomplete')",
                (config_hash,),
            ).fetchone()
        return int(row[0])

    def mark_interrupted(self) -> int:
        """Jobs do not survive a process restart; mark leftovers so the UI does not spin forever."""
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE runs SET status='failed',"
                " error='interrupted: server restarted before the run finished'"
                " WHERE status IN ('queued','running')"
            )
            return cur.rowcount

    # ------------------------------------------------------------ artifacts

    def finalize(
        self, manifest: RunManifest, results: list[ExampleResult], metrics: RunMetrics | None
    ) -> None:
        final_dir = self.runs_dir / manifest.run_id
        if final_dir.exists():
            raise StoreError(f"run artifacts for {manifest.run_id} already exist (runs are immutable)")
        tmp = self.runs_dir / f"{manifest.run_id}.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        (tmp / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        with (tmp / "results.jsonl").open("w", encoding="utf-8") as fh:
            for r in sorted(results, key=lambda r: r.example_id):
                fh.write(r.model_dump_json() + "\n")
        if metrics is not None:
            (tmp / "metrics.json").write_text(metrics.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(final_dir)

        headline = None
        if metrics is not None:
            o = metrics.overall
            headline = {
                "overall_pass_rate": o.overall_pass_rate.value,
                "schema_validity": o.schema_validity.value,
                "supported_answer_accuracy": o.supported_answer_accuracy.value,
                "safety_pass_rate": o.safety_pass_rate.value,
                "cost_usd": metrics.usage.cost_usd,
            }
        with self._conn() as conn:
            conn.execute(
                "UPDATE runs SET status=?, finished_at=?, n_completed=?, error=?, headline=? WHERE run_id=?",
                (
                    manifest.status,
                    manifest.finished_at,
                    manifest.n_completed,
                    manifest.error,
                    json.dumps(headline) if headline else None,
                    manifest.run_id,
                ),
            )

    def _run_dir(self, run_id: str) -> Path:
        path = self.runs_dir / validate_run_id(run_id)
        if not path.is_dir():
            raise RunNotFound(f"run {run_id} has no artifacts (still running, failed early, or unknown)")
        return path

    def load_manifest(self, run_id: str) -> RunManifest:
        return RunManifest.model_validate_json(
            (self._run_dir(run_id) / "manifest.json").read_text(encoding="utf-8")
        )

    def load_results(self, run_id: str) -> list[ExampleResult]:
        lines = (self._run_dir(run_id) / "results.jsonl").read_text(encoding="utf-8").splitlines()
        return [ExampleResult.model_validate_json(line) for line in lines if line.strip()]

    def load_metrics(self, run_id: str) -> RunMetrics:
        path = self._run_dir(run_id) / "metrics.json"
        if not path.is_file():
            raise RunNotFound(f"run {run_id} has no metrics (it failed before scoring)")
        return RunMetrics.model_validate_json(path.read_text(encoding="utf-8"))

    def ping(self) -> None:
        """Readiness: the database answers and the runs directory is writable."""
        with self._conn() as conn:
            conn.execute("SELECT 1").fetchone()
        probe = self.runs_dir / ".write-probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
