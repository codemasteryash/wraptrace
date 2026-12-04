"""Evidence-linked Markdown report.

The JSON report is the machine contract. The Markdown report is the human
contract: every factual section points at the ledger IDs that support it, and
missing evidence is shown as missing rather than smoothed over.
"""

from __future__ import annotations

from typing import Any

_MAX_DIFF = 20_000


def _cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "_None._"
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(value) for value in row) + " |")
    return "\n".join(lines)


def _fmt(value: Any, digits: int = 3) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return "" if value is None else str(value)


def _evidence_keys(report: dict[str, Any]) -> dict[str, str]:
    return {
        str(item.get("key") or item.get("evidence_id")): str(item.get("evidence_id"))
        for item in report.get("evidence", [])
    }


def _claim_lines(report: dict[str, Any], keys: dict[str, str]) -> list[str]:
    lines: list[str] = []
    for claim in report.get("claims", []):
        ids = claim.get("evidence_ids") or []
        citations = ", ".join(f"`{evidence_id}`" for evidence_id in ids) or "no cited evidence"
        support = "supported" if claim.get("supported") else "unsupported"
        lines.append(f"- {claim.get('claim')} — {support} ({citations})")
    return lines or ["_No claims were recorded._"]


def _log_section(report: dict[str, Any], keys: dict[str, str]) -> list[str]:
    log = report.get("log_intelligence") or {}
    if not log.get("provided"):
        return ["No log corpus was supplied for this run."]
    stats = log.get("group_statistics") or {}
    lines = [
        f"- Files: {len(log.get('files') or [])}",
        f"- Lines: {stats.get('line_count', 0)}",
        f"- Bursts: {(log.get('burst_metadata') or {}).get('burst_count', 0)}",
        f"- Template groups: {stats.get('group_count', 0)} "
        f"({stats.get('novel_group_count', 0)} novel, {stats.get('recurring_group_count', 0)} recurring)",
        f"- Evidence: `{keys.get('log.groups', 'missing')}`",
        "",
    ]
    files = [
        [
            item.get("path"),
            item.get("line_count"),
            item.get("truncated"),
            item.get("redactions"),
            item.get("artifact_path"),
        ]
        for item in (log.get("files") or [])[:24]
    ]
    lines.append(_table(["File", "Lines", "Truncated", "Redactions", "Artifact"], files))
    lines.append("")

    groups = []
    for group in (log.get("groups") or [])[:15]:
        status = "novel" if group.get("novel") else ("recurring" if group.get("recurring") else "unknown")
        facts = (group.get("extraction") or {}).get("facts") or {}
        groups.append(
            [
                group.get("group_id"),
                group.get("level"),
                group.get("count"),
                group.get("template"),
                status,
                ", ".join(str(value) for value in (facts.get("failure_mode") or [])[:2]),
            ]
        )
    lines.append(_table(["Group", "Level", "Count", "Template", "History", "Failure mode"], groups))
    return lines


def _history_section(report: dict[str, Any], keys: dict[str, str]) -> list[str]:
    history = report.get("historical_intelligence") or {}
    matches = history.get("matches") or []
    if not matches:
        return ["No historical incident was retrieved."]
    lines = [f"- Evidence: `{keys.get('history.match', 'missing')}`, `{keys.get('history.structural', 'missing')}`", ""]
    rows = []
    for item in matches[:10]:
        comparison = item.get("metric_comparison") or {}
        regressions = ", ".join(comparison.get("regressions") or []) or "none"
        rows.append(
            [
                item.get("incident_id"),
                item.get("title"),
                _fmt(item.get("score"), 3),
                _fmt((item.get("structural_overlap") or {}).get("containment"), 2),
                ", ".join(item.get("tags") or []),
                "yes" if item.get("fix_verified") else "no",
                regressions,
            ]
        )
    lines.append(
        _table(
            ["Incident", "Title", "Score", "Structural", "Tags", "Fix verified", "Metric regressions"],
            rows,
        )
    )
    verified = history.get("verified_fixes") or []
    if verified:
        lines += ["", "### Verified fixes", ""]
        for item in verified[:5]:
            lines.append(
                f"- **{item.get('incident_id')}** — {item.get('fix')} "
                f"(score {_fmt(item.get('score'), 3)})"
            )
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    keys = _evidence_keys(report)
    diagnosis = report.get("diagnosis") or {}
    incident = report.get("incident") or {}
    verification = report.get("verification") or {}
    patch = report.get("patch") or {}

    lines: list[str] = [
        f"# WarpTrace incident report — {report.get('run_id')}",
        "",
        f"**Status:** `{report.get('status')}`  ",
        f"**Run mode:** `{report.get('run_mode')}`  ",
        f"**Generated:** {report.get('generated_at')}",
        "",
        "## Incident",
        "",
        _table(
            ["Field", "Value"],
            [
                ["Type", incident.get("type")],
                ["Severity", incident.get("severity")],
                ["Classifier confidence", incident.get("confidence")],
                ["Repository", incident.get("repository")],
                ["Base revision", incident.get("base_sha")],
                ["Target revision", incident.get("target_sha")],
            ],
        ),
        "",
        f"> {incident.get('text', '')}",
        "",
        "## Diagnosis",
        "",
        f"**Consensus:** `{diagnosis.get('consensus_status')}`  ",
        f"**Next action:** `{diagnosis.get('next_action')}`  ",
        f"**Root-cause hypothesis:** `{diagnosis.get('root_cause_hypothesis_id')}`",
        "",
        diagnosis.get("agreed_diagnosis") or "_No agreed diagnosis was recorded._",
        "",
        diagnosis.get("rationale") or "",
        "",
        "### Evidence-linked claims",
        "",
        *_claim_lines(report, keys),
        "",
    ]

    dissent = diagnosis.get("dissent") or []
    if dissent:
        lines += ["### Dissent", ""] + [f"- {item}" for item in dissent] + [""]

    lines += ["## Log intelligence", "", *_log_section(report, keys), ""]
    lines += ["## Historical intelligence", "", *_history_section(report, keys), ""]

    hypotheses = []
    for item in report.get("hypotheses") or []:
        hypotheses.append(
            [
                item.get("agent_id"),
                item.get("hypothesis_id"),
                item.get("claim"),
                _fmt(item.get("confidence"), 2),
                ", ".join(item.get("supporting_evidence_ids") or []),
            ]
        )
    lines += [
        "## Hypotheses",
        "",
        _table(["Agent", "ID", "Claim", "Confidence", "Supporting evidence"], hypotheses),
        "",
    ]

    experiments = []
    for item in report.get("experiments") or []:
        metrics = item.get("metrics") or {}
        experiments.append(
            [
                item.get("experiment_id"),
                item.get("name") or item.get("overrides"),
                _fmt(metrics.get("samples_per_second"), 2),
                _fmt(metrics.get("dataloader_wait_ms"), 2),
                item.get("source_mode"),
            ]
        )
    lines += ["## Experiments", "", _table(["ID", "Experiment", "Samples/s", "Loader ms", "Mode"], experiments), ""]

    lines += [
        "## Patch",
        "",
        _table(
            ["Field", "Value"],
            [
                ["Proposed", patch.get("proposed")],
                ["Changed files", ", ".join(patch.get("changed_existing_files") or [])],
                ["Applied", patch.get("applied")],
                ["Approval", patch.get("approval")],
                ["Promoted to real repo", patch.get("promoted_to_repo")],
                ["Worktree", patch.get("worktree")],
                ["Diff artifact", patch.get("diff_artifact")],
            ],
        ),
        "",
    ]
    rationale = report.get("patch", {}).get("rationale")
    if rationale:
        lines += [rationale, ""]
    diff = (report.get("patch") or {}).get("diff") or ""
    if diff:
        lines += ["```diff", diff[:_MAX_DIFF], "```", ""]

    gate_rows = []
    for gate in verification.get("gates") or []:
        gate_rows.append(
            [
                gate.get("gate"),
                "PASS" if gate.get("passed") else "FAIL",
                gate.get("source_mode"),
                gate.get("detail"),
                keys.get(f"verify.{gate.get('gate')}", "—"),
            ]
        )
    lines += [
        "## Verification",
        "",
        f"**Verdict:** `{verification.get('status')}`",
        f"**Reason:** {verification.get('reason')}",
        f"**Blocked by fixture evidence:** {verification.get('blocked_by_fixture')}",
        "",
        _table(["Gate", "Result", "Source", "Detail", "Evidence"], gate_rows),
        "",
    ]

    profiling = report.get("profiling") or {}
    comparison = profiling.get("comparison") or {}
    metric_rows = []
    for metric_name, delta in (comparison.get("metrics") or {}).items():
        if delta.get("before") is None and delta.get("after") is None:
            continue
        metric_rows.append(
            [
                metric_name,
                delta.get("before"),
                delta.get("after"),
                delta.get("delta"),
                f"{delta.get('delta_pct'):+.1f}%" if delta.get("delta_pct") is not None else "—",
            ]
        )
    if profiling or metric_rows:
        lines += [
            "## Profiling & Comparison (nsys / ncu)",
            "",
            f"- Current profile ID: `{profiling.get('current_profile_id')}`",
            f"- Patched profile ID: `{profiling.get('patched_profile_id')}`",
            f"- Speedup: `{comparison.get('speedup_x')}x`"
            if comparison.get("speedup_x") is not None
            else "- Speedup: `n/a`",
            "",
        ]
        if metric_rows:
            lines += [
                _table(["Metric", "Before", "After", "Delta", "Change %"], metric_rows),
                "",
            ]

    evidence_rows = [
        [
            item.get("evidence_id"),
            item.get("key"),
            item.get("weight"),
            item.get("source"),
            item.get("source_mode"),
            item.get("summary"),
        ]
        for item in report.get("evidence") or []
    ]
    lines += [
        "## Evidence index",
        "",
        _table(["ID", "Key", "Weight", "Source", "Mode", "Summary"], evidence_rows),
        "",
    ]

    if report.get("errors"):
        lines += ["## Errors", ""]
        for error in report["errors"]:
            lines.append(f"- `{error.get('node', 'unknown')}`: {error.get('error')}")
        lines.append("")

    lines += [
        "## Artifacts",
        "",
        f"- JSON report: `{report.get('artifact_path', 'report.json')}`",
        f"- Markdown report: `{report.get('markdown_artifact', 'report.md')}`",
        f"- Metrics: `{report.get('metrics_artifact')}`",
        f"- Log analysis: `{(report.get('log_intelligence') or {}).get('artifact')}`",
        f"- Verification: `{(report.get('verification') or {}).get('artifact_path')}`",
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"


__all__ = ["render_markdown"]
