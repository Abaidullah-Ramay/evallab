"""Fixture judge behaviour and calibration arithmetic."""

from __future__ import annotations

import pytest

from evallab.adapters.judges import FixtureGroundednessJudge, JudgeResult, calibrate
from evallab.data.registry import CalibrationItem, Dataset
from evallab.domain.models import Passage


def test_groundedness_judge_checks_coverage_only() -> None:
    judge = FixtureGroundednessJudge()
    src = [Passage(id="kb-1", title="Trial", text="Every workspace gets a 21-day trial.")]
    assert judge.judge("q", "Every workspace gets a 21-day trial.", src).verdict == "pass"
    assert judge.judge("q", "Lifetime licenses cost $99 forever.", src).verdict == "fail"
    assert judge.judge("q", "", src).verdict == "fail"


def test_fixture_judge_calibration_on_committed_items(dataset: Dataset) -> None:
    report = calibrate(FixtureGroundednessJudge(), dataset.calibration, dataset.passage_by_id)
    # The groundedness-only judge checks term coverage, not meaning, so it passes answers that
    # reuse source words but are wrong: superseded policy (cal-03/04), off-question sentences
    # (cal-07/09/13), a mostly-covered hallucination ("Singapore", cal-11) and a negation flip
    # ("SMS codes are not supported" -> "you can use SMS codes", cal-16). Only cal-06 is caught.
    assert report.n_scored == 16
    assert report.confusion == {
        "human=pass/judge=pass": 8,
        "human=pass/judge=fail": 0,
        "human=fail/judge=pass": 7,
        "human=fail/judge=fail": 1,
    }
    assert report.agreement == pytest.approx(9 / 16)


class _Scripted:
    model = "scripted"

    def __init__(self, verdicts: list[str | None]) -> None:
        self._verdicts = iter(verdicts)

    def judge(self, question: str, answer: str, sources: list[Passage]) -> JudgeResult:
        v = next(self._verdicts)
        return JudgeResult(v, "r", None if v else "error")  # type: ignore[arg-type]


def test_kappa_and_unscored_items() -> None:
    passages = {"p": Passage(id="p", title="t", text="x")}
    items = tuple(
        CalibrationItem(id=str(i), question="q", passage_id="p", answer="a", human_label=label)
        for i, label in enumerate(["pass", "pass", "fail", "fail", "pass"])
    )
    report = calibrate(_Scripted(["pass", "fail", "fail", "fail", None]), items, passages)
    assert report.n_scored == 4 and report.agreement == pytest.approx(0.75)
    # p_o = .75; p_e = .5*.25 + .5*.75 = .5; kappa = (.75-.5)/(1-.5) = .5
    assert report.cohen_kappa == pytest.approx(0.5)
