"""Headless Streamlit check (no browser): the UI explains clearly when the API is down.

The full browser flow lives in scripts/ui_smoke.py (`make e2e`)."""

from __future__ import annotations

import socket

import pytest
from streamlit.testing.v1 import AppTest

from evallab.config import PROJECT_ROOT


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_ui_reports_unreachable_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVALLAB_API_URL", f"http://127.0.0.1:{_free_port()}")
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "ui"))
    monkeypatch.chdir(PROJECT_ROOT / "ui")
    at = AppTest.from_file(str(PROJECT_ROOT / "ui" / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert any("Cannot reach the EvalLab API" in e.value for e in at.error)
