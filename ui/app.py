"""EvalLab work surface (Streamlit). Run with ``make ui`` while the API is running.

Pages: Overview (dataset provenance + one-click fixture demo), Run evaluation, Runs (per-example
inspection with local traces), Compare & gate, Judge calibration. Every page states whether the
data shown comes from FIXTURE (simulated) or LIVE provider runs.
"""

from __future__ import annotations

import json
import time
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from api_client import ApiError, EvalLabClient

st.set_page_config(page_title="EvalLab", page_icon=":material/fact_check:", layout="wide")

# Reference categorical slots 1-2 (validated default palette); text stays in text inks.
BASELINE_COLOR, CANDIDATE_COLOR = "#257de0", "#f47230"
HEADLINE = (
    "overall_pass_rate",
    "schema_validity",
    "supported_answer_accuracy",
    "abstention_accuracy",
    "citation_validity",
    "extraction_exact_match",
    "safety_pass_rate",
)
CHANGE_LABELS = {
    "regressed": "Regressed",
    "fixed": "Fixed",
    "still_failing": "Still failing",
    "still_passing": "Still passing",
}


@st.cache_resource
def client() -> EvalLabClient:
    return EvalLabClient()


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Run an API call; show a readable error and stop the page instead of a stack trace."""
    try:
        return fn(*args, **kwargs)
    except ApiError as exc:
        st.error(str(exc), icon=":material/error:")
        st.stop()


def mode_badge(mode: str) -> str:
    return ":orange-badge[LIVE provider]" if mode == "live" else ":blue-badge[FIXTURE · simulated]"


def run_label(row: dict[str, Any]) -> str:
    return f"{row['config_id']} · {row['split']} · {row['run_id'][:15]} · {row['status']}"


# ------------------------------------------------------------------ sidebar


def sidebar(system: dict[str, Any]) -> None:
    with st.sidebar:
        st.markdown("### EvalLab")
        st.caption("Evaluation & regression workbench")
        if system["live_enabled"]:
            lim = system["live_limits"]
            st.warning(
                f"Live runs ENABLED · cap {lim['max_examples']} examples · budget "
                f"${lim['budget_usd']:.2f}/run",
                icon=":material/payments:",
            )
        else:
            st.info(
                "Fixture mode only. Live (paid) runs are disabled on the server.", icon=":material/science:"
            )
        ds = system["dataset"]
        st.caption(
            f"Dataset **{ds['id']}/{ds['version']}** · sha256 `{ds['sha256'][:12]}`  \n"
            "All data is fictional. Hosted tracing: disabled."
        )


# ------------------------------------------------------------------ pages


def page_overview() -> None:
    api = client()
    ds = call(api.datasets)[0]
    st.title("Quillstone Help Center — evaluation workbench")
    st.markdown(
        "EvalLab scores a small grounded-QA and ticket-extraction pipeline on a versioned, "
        "fictional dataset, "
        "compares a candidate configuration against a baseline, and **gates regressions** "
        "(schema validity, supported-answer accuracy, safety)."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dev examples", ds["counts"]["dev"]["total"])
    c2.metric("Holdout examples", ds["counts"]["holdout"]["total"])
    c3.metric("KB passages", ds["kb_passages"])
    c4.metric("Train exemplars", ds["counts"]["train"]["total"], help="Few-shot pool only; never scored.")

    st.subheader("Guided demo (fixture mode, no API key)")
    st.markdown(
        "Runs the baseline, an **intentionally regressed** candidate and an improved candidate on the dev "
        "split, then opens the comparison. Outputs come from a deterministic simulated model."
    )
    if st.button("Run fixture demo", type="primary", icon=":material/play_arrow:"):
        ids: dict[str, str] = {}
        bar = st.progress(0.0, text="Starting…")
        configs = ("fixture-baseline", "fixture-candidate-regressed", "fixture-candidate-improved")
        for i, cfg in enumerate(configs):
            bar.progress(i / len(configs), text=f"Running {cfg}…")
            ids[cfg] = wait_for_run(call(api.start_run, cfg, "dev", None)["run_id"])
        bar.progress(1.0, text="Done")
        st.session_state["compare_pair"] = (ids["fixture-baseline"], ids["fixture-candidate-regressed"])
        st.success(
            "Demo runs finished. Open **Compare & gate** to inspect the regression.", icon=":material/done:"
        )

    st.subheader("Dataset provenance")
    left, right = st.columns([3, 2])
    with left:
        counts = pd.DataFrame(ds["counts"]).T[["answerable", "unsupported", "extraction", "total"]]
        st.dataframe(counts, width="stretch")
        tags = pd.DataFrame(ds["tag_counts"]).fillna(0).astype(int)
        st.caption("Trap tags per split (metrics can be sliced by these)")
        st.dataframe(tags, width="stretch")
    with right:
        st.markdown(
            f"- Generator v{ds['generator_version']}, seed `{ds['seed']}`, reference date "
            f"{ds['reference_date']}\n- sha256 `{ds['sha256']}`\n- {ds['fictional_notice']}"
        )
        st.markdown("**Known synthetic bias**")
        for item in ds["known_bias"]:
            st.markdown(f"- {item}")

    with st.expander("Browse examples"):
        split = st.segmented_control("Split", ["dev", "holdout", "train"], default="dev", key="browse_split")
        rows = call(api.examples, ds["dataset_id"], split or "dev")
        df = pd.DataFrame(rows)[["id", "slice", "tags", "input", "accepted_answers", "gold_source_ids"]]
        st.dataframe(df, hide_index=True, width="stretch")
    with st.expander("Browse knowledge base"):
        st.dataframe(pd.DataFrame(call(api.passages, ds["dataset_id"])), hide_index=True, width="stretch")


def wait_for_run(run_id: str, timeout_s: float = 900) -> str:
    api = client()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        detail = call(api.run, run_id)
        if detail["status"] in ("succeeded", "incomplete", "failed"):
            return run_id
        time.sleep(0.4)
    st.warning(f"Run {run_id} is still running; check the Runs page.")
    return run_id


def page_run() -> None:
    api = client()
    system = call(api.system)
    st.title("Run an evaluation")
    configs = call(api.configs)
    by_id = {c["id"]: c for c in configs}
    cfg_id = st.selectbox(
        "Pipeline configuration", list(by_id), format_func=lambda i: f"{i}  ({by_id[i]['mode']})"
    )
    cfg = by_id[cfg_id]
    st.markdown(f"{mode_badge(cfg['mode'])} " + (f"**{cfg['label']}**" if cfg["label"] else ""))
    st.caption(cfg["description"])
    cols = st.columns(5)
    cols[0].metric("Model", cfg["model"])
    cols[1].metric("Retrieval top-k", cfg["top_k"])
    cols[2].metric("Prompts", f"{cfg['qa_template']} / {cfg['extraction_template']}")
    cols[3].metric("Structured output", "on" if cfg["structured_output"] else "off")
    cols[4].metric("Config hash", cfg["config_hash"][:10])

    with st.form("run"):
        split = st.radio(
            "Split",
            ["dev", "holdout"],
            horizontal=True,
            help="Tune on dev. Holdout is for final confirmation only.",
        )
        limit = st.number_input(
            "Example limit (optional; required ≤ cap for live runs)",
            min_value=0,
            max_value=1000,
            value=0,
            step=1,
        )
        submitted = st.form_submit_button("Start run", type="primary", icon=":material/play_arrow:")
    if cfg["mode"] == "live" and not system["live_enabled"]:
        st.info(
            "This is a LIVE configuration. The server will reject it unless EVALLAB_LIVE_ENABLED=true "
            "and Anthropic credentials are configured.",
            icon=":material/lock:",
        )
    if split == "holdout":
        st.warning(
            "Holdout results must not drive prompt or config choices.", icon=":material/visibility_off:"
        )
    if not submitted:
        return

    accepted = call(api.start_run, cfg_id, split, int(limit) or None)
    run_id = accepted["run_id"]
    for note in accepted["notes"]:
        st.caption(note)
    bar = st.progress(0.0, text="Queued…")
    while True:
        detail = call(api.run, run_id)
        total = max(1, detail["n_examples"])
        bar.progress(
            detail["n_completed"] / total, text=f"{detail['status']} · {detail['n_completed']}/{total}"
        )
        if detail["status"] in ("succeeded", "incomplete", "failed"):
            break
        time.sleep(0.4)
    if detail["status"] == "failed":
        st.error(f"Run failed: {detail['error']}", icon=":material/error:")
        return
    if detail["status"] == "incomplete":
        st.warning("Run is INCOMPLETE (budget or deadline guard skipped examples); gates will reject it.")
    st.success(f"Run {run_id} finished.", icon=":material/done:")
    headline_metrics(detail["metrics"]["overall"])
    st.session_state["selected_run"] = run_id


def headline_metrics(overall: dict[str, Any]) -> None:
    cols = st.columns(len(HEADLINE))
    for col, name in zip(cols, HEADLINE, strict=True):
        r = overall[name]
        col.metric(name.replace("_", " "), pct(r["value"]), help=f"{r['numerator']} / {r['denominator']}")


def page_runs() -> None:
    api = client()
    st.title("Runs")
    rows = call(api.runs)
    if not rows:
        st.info("No runs yet. Start one on **Run evaluation** or use the guided demo on **Overview**.")
        return
    table = pd.DataFrame(
        [
            {
                "run_id": r["run_id"],
                "config": r["config_id"],
                "mode": r["mode"],
                "split": r["split"],
                "status": r["status"],
                "examples": f"{r['n_completed']}/{r['n_examples']}",
                "pass rate": pct((r["headline"] or {}).get("overall_pass_rate")),
                "schema valid": pct((r["headline"] or {}).get("schema_validity")),
                "created": r["created_at"],
            }
            for r in rows
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")

    ids = [r["run_id"] for r in rows]
    default = (
        ids.index(st.session_state["selected_run"]) if st.session_state.get("selected_run") in ids else 0
    )
    run_id = st.selectbox(
        "Inspect run",
        ids,
        index=default,
        format_func=lambda i: run_label(next(r for r in rows if r["run_id"] == i)),
    )
    detail = call(api.run, run_id)
    if detail["status"] in ("queued", "running"):
        st.info(
            f"Run is {detail['status']} ({detail['n_completed']}/{detail['n_examples']}). Refresh to update."
        )
        return
    if detail["status"] == "failed" or not detail.get("metrics"):
        st.error(f"Run failed: {detail.get('error')}")
        return
    manifest, metrics = detail["manifest"], detail["metrics"]
    st.markdown(
        f"{mode_badge(manifest['mode'])} `{manifest['config_id']}` on **{manifest['dataset']['split']}** · "
        f"{manifest['n_examples']} examples · status {manifest['status']}"
    )
    for note in manifest["notes"]:
        st.caption(note)
    headline_metrics(metrics["overall"])

    lat, usage = metrics["latency"], metrics["usage"]
    lat_kind = (
        "local fixture compute time (not model latency)"
        if lat["kind"] == "fixture_compute"
        else "provider wall-clock latency"
    )
    st.caption(
        f"Latency — {lat_kind}: p50 {fmt_ms(lat['p50_ms'])}, p95 {fmt_ms(lat['p95_ms'])} (n={lat['n']}). "
        f"Usage/cost — {usage['cost_note']}"
        + (f" Total ${usage['cost_usd']:.4f}." if usage["cost_usd"] is not None else "")
    )

    tab_slices, tab_examples, tab_report = st.tabs(["Slices & failures", "Per-example results", "Report"])
    with tab_slices:
        slice_rows = [
            {"slice": s, "n": m["n"], **{k: pct(m[k]["value"]) for k in HEADLINE}}
            for s, m in metrics["by_slice"].items()
        ]
        st.dataframe(pd.DataFrame(slice_rows), hide_index=True, width="stretch")
        tag_rows = [
            {"tag": t, "n": m["n"], "pass rate": pct(m["overall_pass_rate"]["value"])}
            for t, m in metrics["by_tag"].items()
        ]
        if tag_rows:
            st.caption("By trap tag")
            st.dataframe(pd.DataFrame(tag_rows), hide_index=True, width="stretch")
        if metrics["failure_reasons"]:
            st.caption("Failure reasons (count of examples)")
            st.dataframe(
                pd.DataFrame(list(metrics["failure_reasons"].items()), columns=["reason", "count"]),
                hide_index=True,
                width="stretch",
            )
    with tab_examples:
        example_browser(call(api.results, run_id))
    with tab_report:
        st.markdown(call(api.report, run_id))


def fmt_ms(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.2f} ms"


def example_browser(results: list[dict[str, Any]]) -> None:
    c1, c2 = st.columns([1, 2])
    only_failed = c1.toggle("Only failed examples", value=True)
    slices = c2.multiselect(
        "Slices",
        ["answerable", "unsupported", "extraction"],
        default=["answerable", "unsupported", "extraction"],
    )
    shown = [r for r in results if r["slice"] in slices and (not only_failed or not r["scores"]["passed"])]
    if not shown:
        st.info("No examples match these filters.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "example": r["example_id"],
                    "slice": r["slice"],
                    "passed": r["scores"]["passed"],
                    "schema valid": r["scores"]["schema_valid"],
                    "reasons": ", ".join(r["failure_reasons"]),
                    "tags": ", ".join(r["tags"]),
                }
                for r in shown
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    pick = st.selectbox("Example detail", [r["example_id"] for r in shown])
    r = next(x for x in shown if x["example_id"] == pick)
    left, right = st.columns(2)
    with left:
        st.markdown("**Raw output (redacted)**")
        st.code(r["raw_output"] or "(no output)", language="json", wrap_lines=True)
        if r["error_type"]:
            st.error(f"{r['error_type']}: {r['error_message']}")
    with right:
        st.markdown(f"**Retrieved:** {', '.join(r['retrieved_ids']) or '—'}")
        st.markdown(f"**Failure reasons:** {', '.join(r['failure_reasons']) or 'none'}")
        if r["judge"]:
            j = r["judge"]
            agree = {True: "agrees", False: "DISAGREES", None: "n/a"}[j["agrees_with_deterministic"]]
            st.markdown(
                f"**Judge** ({j['judge_model']}): {j['verdict']} — {agree} with deterministic check  \n"
                f"_{j['rationale']}_"
            )
        st.markdown("**Trace (local spans)**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "span": s["name"],
                        "ms": round(s["duration_ms"], 3),
                        "attrs": ", ".join(f"{k}={v}" for k, v in s["attrs"].items() if v is not None),
                    }
                    for s in r["spans"]
                ]
            ),
            hide_index=True,
            width="stretch",
        )


def page_compare() -> None:
    api = client()
    st.title("Compare & gate")
    rows = [r for r in call(api.runs) if r["status"] in ("succeeded", "incomplete")]
    if len(rows) < 2:
        st.info("Need at least two finished runs on the same split. Try the guided demo on **Overview**.")
        return
    ids = [r["run_id"] for r in rows]
    label = {r["run_id"]: run_label(r) for r in rows}
    base_default, cand_default = st.session_state.get("compare_pair", default_pair(rows))
    c1, c2 = st.columns(2)
    baseline = c1.selectbox(
        "Baseline run",
        ids,
        format_func=label.get,
        index=ids.index(base_default) if base_default in ids else min(1, len(ids) - 1),
    )
    candidate = c2.selectbox(
        "Candidate run",
        ids,
        format_func=label.get,
        index=ids.index(cand_default) if cand_default in ids else 0,
    )
    if baseline == candidate:
        st.warning("Pick two different runs.")
        return
    data = call(api.compare, baseline, candidate)
    cmp, gate = data["comparison"], data["gate"]
    st.session_state["compare_pair"] = (baseline, candidate)

    if gate["passed"]:
        st.success(f"Gate **{gate['gate']}**: PASS — candidate may ship.", icon=":material/check_circle:")
    else:
        failed = [c["id"] for c in gate["checks"] if not c["passed"]]
        st.error(f"Gate **{gate['gate']}**: FAIL — blocked by {', '.join(failed)}.", icon=":material/block:")
    st.caption(
        cmp["mode_note"] + f" Split {cmp['split']}, n={cmp['n_examples']}, dataset sha256 "
        f"`{cmp['dataset_sha256'][:12]}`."
    )

    counts = cmp["change_counts"]
    cols = st.columns(4)
    for col, key in zip(cols, ("regressed", "fixed", "still_failing", "still_passing"), strict=True):
        col.metric(CHANGE_LABELS[key], counts[key])

    tab_metrics, tab_examples, tab_gate, tab_latency = st.tabs(
        ["Metrics", "Per-example differences", "Gate checks", "Latency & cost"]
    )
    with tab_metrics:
        delta_rows = [d for d in cmp["overall"] if d["baseline"] is not None or d["candidate"] is not None]
        dumbbell(delta_rows)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "metric": d["metric"],
                        "baseline": pct(d["baseline"]),
                        "candidate": pct(d["candidate"]),
                        "delta (pp)": "n/a" if d["delta_pp"] is None else f"{d['delta_pp']:+.1f}",
                        "denominators": f"{d['baseline_den']} / {d['candidate_den']}",
                    }
                    for d in cmp["overall"]
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        with st.expander("By slice"):
            for s, deltas in cmp["by_slice"].items():
                st.markdown(f"**{s}**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "metric": d["metric"],
                                "baseline": pct(d["baseline"]),
                                "candidate": pct(d["candidate"]),
                                "delta (pp)": "n/a" if d["delta_pp"] is None else f"{d['delta_pp']:+.1f}",
                            }
                            for d in deltas
                            if d["baseline_den"] or d["candidate_den"]
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )
    with tab_examples:
        diff_browser(cmp["examples"])
    with tab_gate:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "check": ("✅ " if c["passed"] else "⛔ ") + c["id"],
                        "observed": c["observed"],
                        "threshold": c["threshold"],
                        "description": c["description"],
                    }
                    for c in gate["checks"]
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Download gate report (JSON)",
            data=json.dumps(gate, indent=2),
            file_name=f"gate-{candidate}.json",
            mime="application/json",
        )
    with tab_latency:
        latency_panel(baseline, candidate)


def default_pair(rows: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    """Newest non-baseline run as candidate; newest *baseline* config on the same split as baseline."""
    candidate = next((r for r in rows if "baseline" not in r["config_id"]), None)
    if candidate is None:
        return None, None
    baseline = next(
        (r for r in rows if "baseline" in r["config_id"] and r["split"] == candidate["split"]), None
    )
    return (baseline["run_id"] if baseline else None), candidate["run_id"]


def dumbbell(rows: list[dict[str, Any]]) -> None:
    data = pd.DataFrame(
        [
            {"metric": d["metric"], "run": "Baseline", "value": d["baseline"]}
            for d in rows
            if d["baseline"] is not None
        ]
        + [
            {"metric": d["metric"], "run": "Candidate", "value": d["candidate"]}
            for d in rows
            if d["candidate"] is not None
        ]
    )
    if data.empty:
        return
    order = [d["metric"] for d in rows]
    color = alt.Color(
        "run:N",
        scale=alt.Scale(domain=["Baseline", "Candidate"], range=[BASELINE_COLOR, CANDIDATE_COLOR]),
        legend=alt.Legend(title=None, orient="top"),
    )
    y = alt.Y("metric:N", sort=order, title=None, axis=alt.Axis(labelLimit=240))
    x = alt.X("value:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", grid=True), title=None)
    rule = (
        alt.Chart(data)
        .mark_rule(color="#9c9c9c", strokeWidth=2)
        .encode(y=y, x=alt.X("min(value):Q"), x2="max(value):Q")
    )
    points = (
        alt.Chart(data)
        .mark_circle(size=110, opacity=1, stroke="white", strokeWidth=2)
        .encode(
            y=y,
            x=x,
            color=color,
            tooltip=[alt.Tooltip("metric:N"), alt.Tooltip("run:N"), alt.Tooltip("value:Q", format=".1%")],
        )
    )
    st.altair_chart((rule + points).properties(height=34 * len(order)), width="stretch")


def diff_browser(examples: list[dict[str, Any]]) -> None:
    c1, c2 = st.columns([2, 2])
    changes = c1.multiselect(
        "Change", list(CHANGE_LABELS), default=["regressed"], format_func=CHANGE_LABELS.get
    )
    focus = c2.segmented_control("Focus", ["All", "Citations", "Format", "Safety"], default="All")
    prefix = {"Citations": "citation:", "Format": "format:", "Safety": "safety:"}.get(focus or "All")

    def matches(e: dict[str, Any]) -> bool:
        if e["change"] not in changes:
            return False
        return prefix is None or any(
            r.startswith(prefix) for r in e["candidate_reasons"] + e["baseline_reasons"]
        )

    shown = [e for e in examples if matches(e)]
    if not shown:
        st.info("No examples match these filters.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "example": e["example_id"],
                    "slice": e["slice"],
                    "change": CHANGE_LABELS[e["change"]],
                    "candidate reasons": ", ".join(e["candidate_reasons"]),
                    "baseline reasons": ", ".join(e["baseline_reasons"]),
                    "output changed": e["output_changed"],
                }
                for e in shown
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    pick = st.selectbox("Side-by-side", [e["example_id"] for e in shown])
    e = next(x for x in shown if x["example_id"] == pick)
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Baseline** — {'pass' if e['baseline_passed'] else 'fail'}")
        st.code(e["baseline_output"] or "(no output)", language="json", wrap_lines=True)
    with right:
        st.markdown(f"**Candidate** — {'pass' if e['candidate_passed'] else 'fail'}")
        st.code(e["candidate_output"] or "(no output)", language="json", wrap_lines=True)


def latency_panel(baseline: str, candidate: str) -> None:
    api = client()
    runs = {"Baseline": call(api.run, baseline), "Candidate": call(api.run, candidate)}
    rows = []
    for name, d in runs.items():
        lat, usage = d["metrics"]["latency"], d["metrics"]["usage"]
        rows.append(
            {
                "run": name,
                "mode": d["mode"],
                "latency kind": lat["kind"],
                "n": lat["n"],
                "p50": fmt_ms(lat["p50_ms"]),
                "p95": fmt_ms(lat["p95_ms"]),
                "input tokens": usage["input_tokens"] if usage["input_tokens"] is not None else "unknown",
                "output tokens": usage["output_tokens"] if usage["output_tokens"] is not None else "unknown",
                "est. cost": f"${usage['cost_usd']:.4f}" if usage["cost_usd"] is not None else "unknown",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if all(d["mode"] == "fixture" for d in runs.values()):
        st.info(
            "Both runs are fixture runs: latency is local CPU time of the simulated model and "
            "tokens/cost are "
            "unavailable. Real latency and cost appear only for live provider runs.",
            icon=":material/info:",
        )
        return
    points = []
    for name, d in runs.items():
        if d["mode"] != "live":
            continue
        for r in call(api.results, d["run_id"]):
            if r["latency_ms"] is not None and r["error_type"] is None:
                points.append({"run": name, "example": r["example_id"], "latency_ms": r["latency_ms"]})
    if points:
        chart = (
            alt.Chart(pd.DataFrame(points))
            .mark_tick(thickness=2, size=22)
            .encode(
                x=alt.X("latency_ms:Q", title="Provider latency (ms)"),
                y=alt.Y("run:N", title=None),
                color=alt.Color(
                    "run:N",
                    scale=alt.Scale(
                        domain=["Baseline", "Candidate"], range=[BASELINE_COLOR, CANDIDATE_COLOR]
                    ),
                    legend=alt.Legend(title=None, orient="top"),
                ),
                tooltip=["run", "example", alt.Tooltip("latency_ms:Q", format=".0f")],
            )
        )
        st.altair_chart(chart.properties(height=140), width="stretch")


def page_judge() -> None:
    api = client()
    st.title("Judge calibration")
    st.markdown(
        "The optional rubric judge is **advisory**: it never feeds the gate. Before trusting it, measure its "
        "agreement with labeled items. The fixture judge below checks term coverage only, so it is expected "
        "to be poorly calibrated — that is the lesson it demonstrates."
    )
    rep = call(api.calibration)
    c1, c2, c3 = st.columns(3)
    c1.metric("Agreement", pct(rep["agreement"]), help=f"{rep['n_scored']} labeled items")
    c2.metric("Cohen's kappa", "n/a" if rep["cohen_kappa"] is None else f"{rep['cohen_kappa']:.2f}")
    c3.metric("Judge", rep["judge_model"])
    conf = rep["confusion"]
    st.dataframe(
        pd.DataFrame(
            {
                "judge: pass": [conf["human=pass/judge=pass"], conf["human=fail/judge=pass"]],
                "judge: fail": [conf["human=pass/judge=fail"], conf["human=fail/judge=fail"]],
            },
            index=["human: pass", "human: fail"],
        ),
        width="stretch",
    )
    st.caption(
        rep["note"] + " Live judge calibration: `evallab calibrate-judge --provider anthropic` (paid)."
    )
    st.dataframe(pd.DataFrame(rep["rows"]), hide_index=True, width="stretch")


# ------------------------------------------------------------------ main


def main() -> None:
    try:
        system = client().system()
    except ApiError as exc:
        st.title("EvalLab")
        st.error(str(exc), icon=":material/cloud_off:")
        st.code("make api   # starts the API on http://127.0.0.1:8109", language="bash")
        return
    sidebar(system)
    nav = st.navigation(
        [
            st.Page(
                page_overview, title="Overview", icon=":material/home:", url_path="overview", default=True
            ),
            st.Page(page_run, title="Run evaluation", icon=":material/play_circle:", url_path="run"),
            st.Page(page_runs, title="Runs", icon=":material/list_alt:", url_path="runs"),
            st.Page(
                page_compare, title="Compare & gate", icon=":material/compare_arrows:", url_path="compare"
            ),
            st.Page(page_judge, title="Judge calibration", icon=":material/gavel:", url_path="judge"),
        ]
    )
    nav.run()


main()
