"""FastAPI application: datasets, configs, eval runs, comparisons/gates, reports, probes.

Local tool, no authentication: it binds to loopback by default. The only mutation is starting
a run; live (paid) runs additionally require ``EVALLAB_LIVE_ENABLED=true`` on the server, so a
client cannot opt itself into spending. Errors use one envelope: ``{"error": {code, message}}``.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse

from evallab import __version__
from evallab.adapters.judges import CalibrationReport, FixtureGroundednessJudge, calibrate
from evallab.api.schemas import (
    ComparisonResponse,
    ErrorResponse,
    RunAccepted,
    RunCreate,
    RunDetail,
    SystemInfo,
)
from evallab.config import Settings, get_settings
from evallab.data.registry import DatasetError, load_dataset
from evallab.domain.compare import ComparisonError
from evallab.domain.models import ExampleResult, Split
from evallab.services.jobs import JobManager
from evallab.services.registry import ConfigError
from evallab.services.runner import RunRequestError
from evallab.services.store import RunNotFound, validate_run_id
from evallab.services.workbench import Workbench, render_run_report

log = logging.getLogger("evallab.api")


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        wb = Workbench.from_settings(settings)
        interrupted = wb.store.mark_interrupted()
        if interrupted:
            log.warning("marked %d interrupted run(s) as failed", interrupted)
        app.state.wb = wb
        app.state.jobs = JobManager(wb, settings.max_parallel_runs)
        yield
        app.state.jobs.shutdown()

    app = FastAPI(
        title="EvalLab API",
        version=__version__,
        description=(
            "Reproducible evaluation, comparison and regression gating for a fictional "
            "FAQ/extraction workload."
        ),
        lifespan=lifespan,
        # Documents the shared error envelope on every route in the OpenAPI schema.
        responses={
            404: {"model": ErrorResponse, "description": "Unknown dataset, config or run"},
            409: {"model": ErrorResponse, "description": "Runs are not comparable"},
            422: {"model": ErrorResponse, "description": "Invalid or refused request"},
        },
    )

    # ------------------------------------------------------------- error mapping

    @app.exception_handler(RunNotFound)
    async def _not_found(_: Request, exc: RunNotFound) -> JSONResponse:
        return _error(404, "not_found", str(exc))

    @app.exception_handler(RunRequestError)
    async def _bad_run(_: Request, exc: RunRequestError) -> JSONResponse:
        return _error(422, "run_rejected", str(exc))

    @app.exception_handler(ComparisonError)
    async def _bad_compare(_: Request, exc: ComparisonError) -> JSONResponse:
        return _error(409, "incompatible_runs", str(exc))

    @app.exception_handler(ConfigError)
    async def _bad_config(_: Request, exc: ConfigError) -> JSONResponse:
        return _error(404 if "unknown" in str(exc) else 422, "config_error", str(exc))

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {"msg": "invalid request", "loc": ()}
        loc = ".".join(str(p) for p in first.get("loc", ()))
        return _error(422, "validation_error", f"{loc}: {first.get('msg')}")

    @app.exception_handler(HTTPException)
    async def _http(_: Request, exc: HTTPException) -> JSONResponse:
        return _error(exc.status_code, "http_error", str(exc.detail))

    def wb_of(request: Request) -> Workbench:
        wb: Workbench = request.app.state.wb
        return wb

    # ------------------------------------------------------------------ probes

    @app.get("/healthz", tags=["probes"])
    def healthz() -> dict[str, str]:
        """Liveness: the process is up. Does not touch storage."""
        return {"status": "ok"}

    @app.get("/readyz", tags=["probes"])
    def readyz(request: Request) -> JSONResponse:
        """Readiness: dataset hashes verify, run store is writable, configs parse."""
        checks: dict[str, str] = {}
        wb = wb_of(request)
        try:
            load_dataset(wb.dataset.root, verify=True)
            checks["dataset"] = "ok"
        except DatasetError as exc:
            checks["dataset"] = f"fail: {exc}"
        try:
            wb.store.ping()
            checks["store"] = "ok"
        except OSError as exc:
            checks["store"] = f"fail: {exc}"
        try:
            wb.pipelines.all()
            checks["configs"] = "ok"
        except ConfigError as exc:
            checks["configs"] = f"fail: {exc}"
        ready = all(v == "ok" for v in checks.values())
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"status": "ready" if ready else "not_ready", "checks": checks},
        )

    @app.get("/system", response_model=SystemInfo, tags=["probes"])
    def system(request: Request) -> SystemInfo:
        wb = wb_of(request)
        return SystemInfo(
            service="evallab",
            version=__version__,
            default_mode="fixture",
            live_enabled=settings.live_enabled,
            live_limits={
                "max_examples": settings.live_max_examples,
                "max_tokens": settings.live_max_tokens,
                "max_concurrency": settings.live_max_concurrency,
                "timeout_s": settings.live_timeout_s,
                "max_retries": settings.live_max_retries,
                "budget_usd": settings.live_budget_usd,
                "run_deadline_s": settings.run_deadline_s,
            },
            hosted_tracing="disabled",
            dataset={"id": wb.dataset.dataset_id, "version": wb.dataset.version, "sha256": wb.dataset.sha256},
        )

    # ---------------------------------------------------------------- datasets

    @app.get("/datasets", tags=["datasets"])
    def datasets(request: Request) -> list[dict[str, Any]]:
        m = wb_of(request).dataset.manifest
        keys = (
            "dataset_id",
            "version",
            "generator_version",
            "seed",
            "reference_date",
            "sha256",
            "counts",
            "tag_counts",
            "kb_passages",
            "fictional_notice",
            "known_bias",
            "files",
        )
        return [{k: m[k] for k in keys}]

    @app.get("/datasets/{dataset_id}/examples", tags=["datasets"])
    def examples(
        request: Request,
        dataset_id: str,
        split: Literal["train", "dev", "holdout"] = "dev",
        slice: Annotated[str | None, Query(alias="slice")] = None,
        tag: str | None = None,
    ) -> list[dict[str, Any]]:
        ds = wb_of(request).dataset
        if dataset_id != ds.dataset_id:
            raise HTTPException(404, f"unknown dataset {dataset_id!r}")
        rows = ds.examples(Split(split))
        return [
            e.model_dump(mode="json")
            for e in rows
            if (slice is None or e.slice.value == slice) and (tag is None or tag in e.tags)
        ]

    @app.get("/datasets/{dataset_id}/passages", tags=["datasets"])
    def passages(request: Request, dataset_id: str) -> list[dict[str, Any]]:
        ds = wb_of(request).dataset
        if dataset_id != ds.dataset_id:
            raise HTTPException(404, f"unknown dataset {dataset_id!r}")
        return [p.model_dump(mode="json") for p in ds.passages]

    # ----------------------------------------------------------------- configs

    @app.get("/configs", tags=["configs"])
    def configs(request: Request) -> list[dict[str, Any]]:
        out = []
        for loaded in wb_of(request).pipelines.all():
            c = loaded.config
            out.append(
                {
                    "id": c.id,
                    "label": c.label,
                    "description": c.description,
                    "mode": c.mode,
                    "provider": c.model.provider,
                    "model": c.model.model,
                    "top_k": c.retrieval.top_k,
                    "qa_template": c.prompt.qa_template,
                    "extraction_template": c.prompt.extraction_template,
                    "structured_output": c.model.structured_output,
                    "judge": c.judge.enabled,
                    "config_hash": loaded.config_hash,
                }
            )
        return out

    @app.get("/configs/{config_id}", tags=["configs"])
    def config_detail(request: Request, config_id: str) -> dict[str, Any]:
        wb = wb_of(request)
        loaded = wb.pipelines.get(config_id)
        prompts = {
            name: (wb.settings.prompts_dir / f"{name}.txt").read_text(encoding="utf-8")
            for name in loaded.templates
        }
        return {
            "config": loaded.config.model_dump(mode="json"),
            "config_hash": loaded.config_hash,
            "prompt_hashes": loaded.prompt_hashes,
            "prompts": prompts,
        }

    # --------------------------------------------------------------- eval runs

    @app.post("/eval-runs", status_code=202, response_model=RunAccepted, tags=["runs"])
    def create_run(request: Request, body: RunCreate) -> RunAccepted:
        manifest = request.app.state.jobs.submit(body.config_id, Split(body.split), body.limit)
        return RunAccepted(
            run_id=manifest.run_id,
            status=manifest.status,
            mode=manifest.mode,
            n_examples=manifest.n_examples,
            notes=manifest.notes,
        )

    @app.get("/eval-runs", tags=["runs"])
    def list_runs(request: Request, limit: Annotated[int, Query(ge=1, le=500)] = 100) -> list[dict[str, Any]]:
        return wb_of(request).store.list_runs(limit)

    @app.get("/eval-runs/{run_id}", response_model=RunDetail, tags=["runs"])
    def run_detail(request: Request, run_id: str) -> RunDetail:
        wb = wb_of(request)
        row = wb.store.get_row(run_id)
        detail = RunDetail(**{k: row[k] for k in RunDetail.model_fields if k in row})
        if row["status"] in ("succeeded", "incomplete", "failed"):
            try:
                detail.manifest = wb.store.load_manifest(run_id)
                detail.metrics = wb.store.load_metrics(run_id)
            except RunNotFound:
                pass  # failed before artifacts/metrics existed; the row carries the error
        return detail

    @app.get("/eval-runs/{run_id}/results", response_model=list[ExampleResult], tags=["runs"])
    def run_results(
        request: Request,
        run_id: str,
        slice: Annotated[str | None, Query(alias="slice")] = None,
        only_failed: bool = False,
    ) -> list[ExampleResult]:
        rows = wb_of(request).store.load_results(run_id)
        return [
            r
            for r in rows
            if (slice is None or r.slice.value == slice) and (not only_failed or not r.scores.passed)
        ]

    # ----------------------------------------------------- comparisons & reports

    @app.get("/comparisons", response_model=ComparisonResponse, tags=["comparisons"])
    def comparisons(
        request: Request, baseline: str, candidate: str, gate: str = "default"
    ) -> ComparisonResponse:
        validate_run_id(baseline)
        validate_run_id(candidate)
        comparison, report = wb_of(request).gate(baseline, candidate, gate)
        return ComparisonResponse(comparison=comparison, gate=report)

    @app.get("/reports/{run_id}", tags=["comparisons"], response_model=None)
    def report(request: Request, run_id: str, format: Literal["md", "json"] = "md") -> Any:
        wb = wb_of(request)
        manifest, metrics = wb.store.load_manifest(run_id), wb.store.load_metrics(run_id)
        if format == "json":
            return {"manifest": manifest.model_dump(mode="json"), "metrics": metrics.model_dump(mode="json")}
        return PlainTextResponse(render_run_report(manifest, metrics), media_type="text/markdown")

    @app.get("/judge/calibration", response_model=CalibrationReport, tags=["judge"])
    def judge_calibration(request: Request) -> CalibrationReport:
        """Fixture judge calibration (deterministic, free). Live judge calibration is CLI-only."""
        wb = wb_of(request)
        return calibrate(FixtureGroundednessJudge(), wb.dataset.calibration, wb.dataset.passage_by_id)

    return app


def run() -> None:
    """Console entry for ``python -m evallab.api.app``; binds to configured host/port."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(create_app(settings), host=settings.api_host, port=settings.api_port)


if __name__ == "__main__":
    run()
