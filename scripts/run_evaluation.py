"""Reproducible fixture evaluation → committed evidence under docs/eval/.

Runs the three fixture configs on dev and holdout in an isolated runtime directory, repeats
the baseline to prove substantive results are identical, applies the default gate to both
candidates, calibrates the fixture judge, and writes small machine-readable artifacts:

    docs/eval/summary.json                 headline metrics, gates, reproducibility check
    docs/eval/<split>/<config>.metrics.json
    docs/eval/<split>/<config>.examples.csv  per-example pass/fail + reasons (no raw outputs)
    docs/eval/<split>/gate-<candidate>.json
    docs/eval/judge_calibration.json

Everything is FIXTURE mode (simulated model). Usage: ``uv run python scripts/run_evaluation.py``.
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

from evallab.adapters.judges import FixtureGroundednessJudge, calibrate
from evallab.config import PROJECT_ROOT, Settings
from evallab.domain.models import Split
from evallab.services.workbench import Workbench

OUT = PROJECT_ROOT / "docs" / "eval"
CONFIGS = ("fixture-baseline", "fixture-candidate-regressed", "fixture-candidate-improved")
SUBSTANTIVE = {
    "example_id",
    "retrieved_ids",
    "raw_output",
    "parsed_output",
    "scores",
    "failure_reasons",
    "judge",
}


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    runtime = PROJECT_ROOT / "runtime" / "evaluation"
    shutil.rmtree(runtime, ignore_errors=True)
    wb = Workbench.from_settings(Settings(runtime_dir=runtime))
    if OUT.exists():
        shutil.rmtree(OUT)
    summary: dict[str, Any] = {
        "mode": "fixture (deterministic simulated model; not a measure of LLM quality)",
        "dataset": {"id": wb.dataset.dataset_id, "version": wb.dataset.version, "sha256": wb.dataset.sha256},
        "gate_policy": wb.gates.get("default").model_dump(),
        "splits": {},
    }

    for split in (Split.DEV, Split.HOLDOUT):
        runs = {cfg: wb.runner.run(cfg, split) for cfg in CONFIGS}
        split_summary: dict[str, Any] = {"runs": {}, "gates": {}}
        for cfg, manifest in runs.items():
            metrics = wb.store.load_metrics(manifest.run_id)
            _write(OUT / split.value / f"{cfg}.metrics.json", json.loads(metrics.model_dump_json()))
            with (OUT / split.value / f"{cfg}.examples.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh, lineterminator="\n")
                writer.writerow(["example_id", "slice", "tags", "passed", "schema_valid", "failure_reasons"])
                for r in wb.store.load_results(manifest.run_id):
                    writer.writerow(
                        [
                            r.example_id,
                            r.slice.value,
                            " ".join(r.tags),
                            r.scores.passed,
                            r.scores.schema_valid,
                            " ".join(r.failure_reasons),
                        ]
                    )
            split_summary["runs"][cfg] = {
                "config_hash": manifest.config_hash,
                "n_examples": manifest.n_examples,
                "status": manifest.status,
                "metrics": {
                    name: {"value": r.value, "numerator": r.numerator, "denominator": r.denominator}
                    for name, r in metrics.overall
                    if name != "n"
                },
                "by_slice_pass_rate": {s: m.overall_pass_rate.value for s, m in metrics.by_slice.items()},
                "failure_reasons": metrics.failure_reasons,
                "judge_agreement": metrics.judge.agreement_with_deterministic.value
                if metrics.judge
                else None,
            }
        base = runs["fixture-baseline"].run_id
        for cand in CONFIGS[1:]:
            comparison, report = wb.gate(base, runs[cand].run_id)
            _write(OUT / split.value / f"gate-{cand}.json", json.loads(report.model_dump_json()))
            split_summary["gates"][cand] = {
                "passed": report.passed,
                "failed_checks": [c.id for c in report.checks if not c.passed],
                "change_counts": comparison.change_counts,
            }

        # Reproducibility: re-run the baseline and compare every substantive field.
        repeat = wb.runner.run("fixture-baseline", split)
        same = [r.model_dump(include=SUBSTANTIVE) for r in wb.store.load_results(base)] == [
            r.model_dump(include=SUBSTANTIVE) for r in wb.store.load_results(repeat.run_id)
        ]
        split_summary["reproducibility_check"] = "identical" if same else "DIFFERENT"
        summary["splits"][split.value] = split_summary
        print(
            f"{split.value}: gates "
            + ", ".join(f"{c}={'PASS' if g['passed'] else 'FAIL'}" for c, g in split_summary["gates"].items())
            + f"; reproducibility {split_summary['reproducibility_check']}"
        )

    cal = calibrate(FixtureGroundednessJudge(), wb.dataset.calibration, wb.dataset.passage_by_id)
    _write(OUT / "judge_calibration.json", json.loads(cal.model_dump_json()))
    summary["judge_calibration"] = {
        "judge": cal.judge_model,
        "agreement": cal.agreement,
        "cohen_kappa": cal.cohen_kappa,
        "n": cal.n_scored,
    }
    _write(OUT / "summary.json", summary)
    print(f"judge calibration: agreement {cal.agreement:.4f}, kappa {cal.cohen_kappa}")
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)}/")
    ok = all(s["reproducibility_check"] == "identical" for s in summary["splits"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
