"""Background execution of evaluation runs for the API.

A bounded thread pool (``EVALLAB_MAX_PARALLEL_RUNS``, default 1) executes prepared runs;
extra submissions queue. Validation happens synchronously in ``submit`` so bad requests fail
fast with a 4xx instead of becoming failed jobs. Jobs are in-process and do not survive a
restart; ``RunStore.mark_interrupted`` cleans up on startup.
"""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor

from evallab.domain.models import RunManifest, Split
from evallab.services.workbench import Workbench

log = logging.getLogger("evallab.jobs")


class JobManager:
    def __init__(self, workbench: Workbench, max_parallel_runs: int) -> None:
        self._wb = workbench
        self._pool = ThreadPoolExecutor(max_workers=max_parallel_runs, thread_name_prefix="evallab-job")
        self._futures: dict[str, Future[RunManifest | None]] = {}

    def submit(self, config_id: str, split: Split, limit: int | None) -> RunManifest:
        prepared = self._wb.runner.prepare(config_id, split, limit)
        run_id = prepared.manifest.run_id

        def _execute() -> RunManifest | None:
            try:
                return self._wb.runner.execute(prepared)
            except Exception as exc:  # job boundary: record the failure instead of losing it in a thread
                log.exception("run %s crashed", run_id)
                self._wb.store.update_status(
                    run_id, "failed", error=f"internal error: {type(exc).__name__}: {exc}"
                )
                return None

        self._futures[run_id] = self._pool.submit(_execute)
        log.info("queued run %s (%s on %s, limit=%s)", run_id, config_id, split.value, limit)
        return prepared.manifest

    def wait(self, run_id: str, timeout: float | None = None) -> RunManifest | None:
        """Block until a run finishes (used by tests and the smoke script)."""
        return self._futures[run_id].result(timeout=timeout)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
