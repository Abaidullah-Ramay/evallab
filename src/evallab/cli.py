"""``evallab`` command line: seed, evaluate, compare, gate, demo, calibrate-judge, runs, report.

Exit codes: 0 success, 1 gate failed (or demo did not behave as expected), 2 usage error /
incompatible runs / invalid configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evallab.adapters.base import AdapterConfigError
from evallab.adapters.judges import build_judge, calibrate
from evallab.config import Settings
from evallab.data.generator import DATASET_ID, DATASET_VERSION, render_files, write_dataset
from evallab.data.registry import DatasetError
from evallab.domain.compare import Comparison, ComparisonError
from evallab.domain.gate import GateReport
from evallab.domain.models import JudgeConfig, RunManifest, Split
from evallab.services.registry import ConfigError
from evallab.services.runner import RunRequestError
from evallab.services.store import RunNotFound
from evallab.services.workbench import Workbench, render_run_report

EXIT_OK, EXIT_GATE_FAILED, EXIT_USAGE = 0, 1, 2


def _pct(v: float | None) -> str:
    return "  n/a " if v is None else f"{v * 100:5.1f}%"


def _print_run(manifest: RunManifest, wb: Workbench) -> None:
    print(f"run {manifest.run_id}  [{manifest.mode}]  status={manifest.status}")
    if manifest.status == "failed":
        print(f"  error: {manifest.error}")
        return
    m = wb.store.load_metrics(manifest.run_id).overall
    for name in (
        "overall_pass_rate",
        "schema_validity",
        "supported_answer_accuracy",
        "abstention_accuracy",
        "citation_validity",
        "extraction_exact_match",
        "safety_pass_rate",
        "error_rate",
    ):
        r = getattr(m, name)
        print(f"  {name:<28}{_pct(r.value)}  ({r.numerator}/{r.denominator})")


def _print_comparison(c: Comparison) -> None:
    print(f"compare {c.baseline_config_id} → {c.candidate_config_id}  split={c.split}  n={c.n_examples}")
    print(f"  {c.mode_note}")
    for d in c.overall:
        delta = "   n/a" if d.delta_pp is None else f"{d.delta_pp:+6.1f}pp"
        print(f"  {d.metric:<28}{_pct(d.baseline)} → {_pct(d.candidate)}  {delta}")
    print("  examples: " + ", ".join(f"{k}={v}" for k, v in c.change_counts.items()))


def _print_gate(r: GateReport) -> None:
    print(f"gate '{r.gate}': {'PASS' if r.passed else 'FAIL'}")
    for chk in r.checks:
        print(
            f"  [{'ok' if chk.passed else 'XX'}] {chk.id:<32} "
            f"observed {chk.observed:<30} threshold {chk.threshold}"
        )
    if r.regressed_examples:
        print(
            f"  regressed examples ({len(r.regressed_examples)}): {', '.join(r.regressed_examples[:12])}"
            + (" …" if len(r.regressed_examples) > 12 else "")
        )


def _write_json(path: str | None, payload: str) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(payload, encoding="utf-8")
        print(f"  wrote {path}")


# ------------------------------------------------------------------ commands


def cmd_seed(args: argparse.Namespace, settings: Settings) -> int:
    if args.check:
        target = settings.data_dir / DATASET_ID / DATASET_VERSION
        drift = [
            n
            for n, text in render_files().items()
            if not (target / n).is_file() or (target / n).read_text(encoding="utf-8") != text
        ]
        if drift:
            print(f"dataset drift: {', '.join(drift)} differ from the generator output", file=sys.stderr)
            return EXIT_GATE_FAILED
        print(f"dataset {DATASET_ID}/{DATASET_VERSION} matches the generator byte-for-byte")
        return EXIT_OK
    path = write_dataset(settings.data_dir)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    print(f"wrote {path}  sha256={manifest['sha256'][:16]}  counts={json.dumps(manifest['counts'])}")
    return EXIT_OK


def cmd_evaluate(args: argparse.Namespace, settings: Settings) -> int:
    wb = Workbench.from_settings(settings)
    manifest = wb.runner.run(
        args.config, Split(args.split), args.limit, on_progress=None if args.quiet else _progress
    )
    if not args.quiet:
        print()
    _print_run(manifest, wb)
    if args.json:
        _write_json(args.json, wb.store.load_metrics(manifest.run_id).model_dump_json(indent=2))
    return EXIT_OK if manifest.status != "failed" else EXIT_USAGE


def _progress(done: int, total: int) -> None:
    print(f"\r  {done}/{total} examples", end="", flush=True)


def cmd_compare(args: argparse.Namespace, settings: Settings) -> int:
    wb = Workbench.from_settings(settings)
    comparison = wb.compare(args.baseline, args.candidate)
    _print_comparison(comparison)
    _write_json(args.json, comparison.model_dump_json(indent=2))
    return EXIT_OK


def cmd_gate(args: argparse.Namespace, settings: Settings) -> int:
    wb = Workbench.from_settings(settings)
    _, report = wb.gate(args.baseline, args.candidate, args.gate)
    _print_gate(report)
    _write_json(args.json, report.model_dump_json(indent=2))
    return EXIT_OK if report.passed else EXIT_GATE_FAILED


def cmd_demo(args: argparse.Namespace, settings: Settings) -> int:
    """The scripted demonstration from docs/PRODUCT.md, entirely in fixture mode."""
    wb = Workbench.from_settings(settings)
    split = Split(args.split)
    out_dir = settings.runtime_dir / "reports"
    print(f"== EvalLab fixture demo on {split.value} (simulated model outputs, no API calls) ==\n")
    runs = {}
    for cfg in ("fixture-baseline", "fixture-candidate-regressed", "fixture-candidate-improved"):
        runs[cfg] = wb.runner.run(cfg, split)
        _print_run(runs[cfg], wb)
        print()
    base = runs["fixture-baseline"].run_id
    outcomes = {}
    for cand in ("fixture-candidate-regressed", "fixture-candidate-improved"):
        comparison, report = wb.gate(base, runs[cand].run_id)
        _print_comparison(comparison)
        _print_gate(report)
        _write_json(str(out_dir / f"gate-{split.value}-{cand}.json"), report.model_dump_json(indent=2))
        _write_json(str(out_dir / f"compare-{split.value}-{cand}.json"), comparison.model_dump_json(indent=2))
        outcomes[cand] = report.passed
        print()
    expected = outcomes == {"fixture-candidate-regressed": False, "fixture-candidate-improved": True}
    print(
        "demo outcome:",
        "as designed (regressed candidate blocked, improved candidate passes)"
        if expected
        else f"UNEXPECTED {outcomes}",
    )
    return EXIT_OK if expected else EXIT_GATE_FAILED


def cmd_calibrate(args: argparse.Namespace, settings: Settings) -> int:
    wb = Workbench.from_settings(settings)
    cfg = JudgeConfig(
        enabled=True,
        provider=args.provider,
        model=args.model
        or ("fixture-groundedness-judge-v1" if args.provider == "fixture" else "claude-opus-5-5"),
    )
    if cfg.provider != "fixture" and not settings.live_enabled:
        raise AdapterConfigError(
            "live judge calibration makes paid calls; set EVALLAB_LIVE_ENABLED=true first"
        )
    report = calibrate(build_judge(cfg, settings), wb.dataset.calibration, wb.dataset.passage_by_id)
    print(
        f"judge {report.judge_model}: agreement {_pct(report.agreement)} "
        f"on {report.n_scored}/{report.n_items} "
        f"labeled items, Cohen's kappa {report.cohen_kappa}"
    )
    for key, count in report.confusion.items():
        print(f"  {key:<24}{count}")
    print(f"  note: {report.note}")
    _write_json(args.json, report.model_dump_json(indent=2))
    return EXIT_OK


def cmd_runs(args: argparse.Namespace, settings: Settings) -> int:
    wb = Workbench.from_settings(settings)
    for row in wb.store.list_runs(args.limit):
        h = row["headline"] or {}
        print(
            f"{row['run_id']:<62} {row['mode']:<8} {row['split']:<8} {row['status']:<11} "
            f"pass={_pct(h.get('overall_pass_rate'))}"
        )
    return EXIT_OK


def cmd_report(args: argparse.Namespace, settings: Settings) -> int:
    wb = Workbench.from_settings(settings)
    print(render_run_report(wb.store.load_manifest(args.run_id), wb.store.load_metrics(args.run_id)), end="")
    return EXIT_OK


def cmd_configs(args: argparse.Namespace, settings: Settings) -> int:
    wb = Workbench.from_settings(settings)
    for loaded in wb.pipelines.all():
        c = loaded.config
        print(
            f"{c.id:<30} {c.mode:<8} {c.model.model:<24} top_k={c.retrieval.top_k} "
            f"prompts={c.prompt.qa_template}/{c.prompt.extraction_template} hash={loaded.config_hash[:12]}"
        )
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="evallab", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("seed", help="(re)generate the synthetic dataset")
    p.add_argument("--check", action="store_true", help="verify committed files match the generator")
    p.set_defaults(func=cmd_seed)

    p = sub.add_parser("evaluate", help="run one pipeline config on a split")
    p.add_argument("--config", required=True)
    p.add_argument("--split", choices=["dev", "holdout"], default="dev")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--json", help="write metrics JSON to this path")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("compare", help="compare two runs")
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--json")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("gate", help="apply a regression gate (exit 1 on failure)")
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--gate", default="default")
    p.add_argument("--json", help="write the machine-readable gate report here")
    p.set_defaults(func=cmd_gate)

    p = sub.add_parser("demo", help="fixture demo: baseline, regressed and improved candidates + gates")
    p.add_argument("--split", choices=["dev", "holdout"], default="dev")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("calibrate-judge", help="measure judge agreement with labeled calibration items")
    p.add_argument("--provider", choices=["fixture", "anthropic"], default="fixture")
    p.add_argument("--model")
    p.add_argument("--json")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("runs", help="list recorded runs")
    p.add_argument("--limit", type=int, default=50)
    p.set_defaults(func=cmd_runs)

    p = sub.add_parser("report", help="print a Markdown report for a run")
    p.add_argument("run_id")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("configs", help="list pipeline configs and their hashes")
    p.set_defaults(func=cmd_configs)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()
    try:
        return int(args.func(args, settings))
    except (
        RunRequestError,
        ComparisonError,
        ConfigError,
        DatasetError,
        RunNotFound,
        AdapterConfigError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
