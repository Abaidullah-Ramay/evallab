"""Thin typed HTTP client used by the Streamlit UI. The UI never imports the engine directly:
everything goes through the API, so what you see is exactly what the API serves."""

from __future__ import annotations

import os
from typing import Any

import httpx

DEFAULT_URL = os.environ.get("EVALLAB_API_URL", "http://127.0.0.1:8109")


class ApiError(RuntimeError):
    """An API call failed; ``message`` is safe to show to the user."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class EvalLabClient:
    def __init__(self, base_url: str = DEFAULT_URL, timeout: float = 15.0) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout)
        self.base_url = base_url

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            resp = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(
                f"Cannot reach the EvalLab API at {self.base_url} ({type(exc).__name__}). "
                "Start it with `make api`."
            ) from exc
        if resp.status_code >= 400:
            try:
                err = resp.json()["error"]
                message = f"{err['message']} ({err['code']})"
            except (ValueError, KeyError, TypeError):
                message = f"HTTP {resp.status_code}"
            raise ApiError(message, resp.status_code)
        if resp.headers.get("content-type", "").startswith("text/"):
            return resp.text
        return resp.json()

    def system(self) -> dict[str, Any]:
        return self._request("GET", "/system")

    def ready(self) -> dict[str, Any]:
        try:
            return self._request("GET", "/readyz")
        except ApiError as exc:
            if exc.status == 503:
                return {"status": "not_ready", "checks": {}}
            raise

    def datasets(self) -> list[dict[str, Any]]:
        return self._request("GET", "/datasets")

    def examples(self, dataset_id: str, split: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/datasets/{dataset_id}/examples", params={"split": split})

    def passages(self, dataset_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/datasets/{dataset_id}/passages")

    def configs(self) -> list[dict[str, Any]]:
        return self._request("GET", "/configs")

    def config(self, config_id: str) -> dict[str, Any]:
        return self._request("GET", f"/configs/{config_id}")

    def start_run(self, config_id: str, split: str, limit: int | None) -> dict[str, Any]:
        body: dict[str, Any] = {"config_id": config_id, "split": split}
        if limit:
            body["limit"] = limit
        return self._request("POST", "/eval-runs", json=body)

    def runs(self) -> list[dict[str, Any]]:
        return self._request("GET", "/eval-runs")

    def run(self, run_id: str) -> dict[str, Any]:
        return self._request("GET", f"/eval-runs/{run_id}")

    def results(self, run_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/eval-runs/{run_id}/results")

    def compare(self, baseline: str, candidate: str, gate: str = "default") -> dict[str, Any]:
        return self._request(
            "GET", "/comparisons", params={"baseline": baseline, "candidate": candidate, "gate": gate}
        )

    def report(self, run_id: str) -> str:
        return self._request("GET", f"/reports/{run_id}")

    def calibration(self) -> dict[str, Any]:
        return self._request("GET", "/judge/calibration")
