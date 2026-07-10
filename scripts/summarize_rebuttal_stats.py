from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


BENCHES = ("rewardbench2", "rmbench", "judgebench")
MAIN_METHODS = ("baseline", "skill_fair", "skill_operational")
ABLATION_METHODS = ("fair_flat_prompt", "flat_prompt", "tool_only")
RESOURCE_SUBSET_METHODS = ("subset_a", "subset_b")


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def num(value: Any) -> float | None:
    if value in (None, "", "NA"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def avg(values: list[float | None]) -> float | None:
    clean = [value for value in values if value is not None]
    return mean(clean) if clean else None


def accuracy_from_metrics(bench: str, metrics: dict[str, Any]) -> float | None:
    if bench == "rewardbench2":
        return num(metrics.get("official_leaderboard_average"))
    if bench == "judgebench":
        return num((metrics.get("overall") or metrics.get("judgebench", {}).get("overall") or {}).get("acc_rate"))
    if bench == "rmbench":
        return num((metrics.get("overall") or metrics.get("rmbench", {}).get("global", {}).get("overall") or {}).get("win_rate"))
    return None


def row_correct(row: dict[str, Any]) -> bool | None:
    if isinstance(row.get("correct"), bool):
        return bool(row["correct"])
    if row.get("official_score") is not None:
        return num(row.get("official_score")) == 1.0
    pred = row.get("predicted_label")
    gold = row.get("gold_label")
    if pred is not None and gold is not None:
        return pred == gold
    return None


def resource_family(path: str) -> str:
    text = str(path)
    if text.startswith("sample/"):
        if "reference" in text or "ground_truth" in text:
            return "sample_reference"
        if "checklist" in text or "constraint" in text:
            return "sample_checklist"
        if "metadata" in text:
            return "sample_metadata"
        return "sample_resource"
    if text.startswith("rubrics/"):
        return "rubric"
    if text.startswith("verifiers/"):
        return "verifier"
    if text.startswith("references/"):
        lower = text.lower()
        if "bias" in lower:
            return "bias_control"
        if "aggregation" in lower:
            return "aggregation"
        if "tool_" in lower:
            return "tool_reference"
        if "output" in lower:
            return "output_format"
        return "principle_reference"
    if text in {"SKILL.md", "resources.yaml:index"}:
        return "controller"
    return "other"


def run_dir(root: Path, method: str, bench: str) -> Path:
    return root / method / bench


def summarize_run(path: Path, bench: str) -> dict[str, Any]:
    metrics = load_json(path / "metrics.json")
    rows = load_jsonl(path / "predictions.jsonl")
    skill_rows = [row for row in rows if row.get("skill_available") or row.get("skill_triggered")]
    resources = []
    runtime_resources = []
    for row in skill_rows:
        resources.extend(str(item) for item in (row.get("resources_viewed") or []))
        runtime_resources.extend(str(item) for item in (row.get("runtime_resources_run") or []))
    family_counts = Counter(resource_family(path) for path in resources + runtime_resources)
    top_resources = Counter(resources + runtime_resources).most_common(12)
    correct_values = [row_correct(row) for row in rows]
    correct_known = [value for value in correct_values if value is not None]
    return {
        "exists": path.exists(),
        "completed": len(rows),
        "metric_accuracy": accuracy_from_metrics(bench, metrics),
        "row_accuracy_like": mean([float(value) for value in correct_known]) if correct_known else None,
        "mean_latency_sec": avg([num(row.get("latency_sec")) for row in rows]),
        "skill_n": len(skill_rows),
        "skill_trigger_rate": avg([1.0 if row.get("skill_triggered") else 0.0 for row in skill_rows]),
        "mean_agent_steps": avg([num(row.get("agent_step_count")) for row in skill_rows]),
        "mean_tool_calls": avg([num(row.get("tool_call_count")) for row in skill_rows]),
        "mean_python_calls": avg([num(row.get("python_sandbox_call_count")) for row in skill_rows]),
        "mean_resource_views": avg([num(row.get("resource_view_count")) for row in skill_rows]),
        "resource_family_counts": dict(sorted(family_counts.items())),
        "top_resources": top_resources,
    }


def index_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows = load_jsonl(path / "predictions.jsonl")
    return {str(row.get("sample_id")): row for row in rows if row.get("sample_id") is not None}


def flip_summary(base: Path, other: Path) -> dict[str, Any]:
    base_rows = index_rows(base)
    other_rows = index_rows(other)
    common = sorted(set(base_rows) & set(other_rows))
    improved = []
    regressed = []
    same_correct = 0
    same_wrong = 0
    for sample_id in common:
        b = row_correct(base_rows[sample_id])
        o = row_correct(other_rows[sample_id])
        if b is False and o is True:
            improved.append(sample_id)
        elif b is True and o is False:
            regressed.append(sample_id)
        elif b is True and o is True:
            same_correct += 1
        elif b is False and o is False:
            same_wrong += 1
    improved_rows = [other_rows[sid] for sid in improved]
    improved_resources = []
    for row in improved_rows:
        improved_resources.extend(str(item) for item in (row.get("resources_viewed") or []))
        improved_resources.extend(str(item) for item in (row.get("runtime_resources_run") or []))
    return {
        "common": len(common),
        "improved_count": len(improved),
        "regressed_count": len(regressed),
        "same_correct_count": same_correct,
        "same_wrong_count": same_wrong,
        "improved_skill_trigger_rate": avg([1.0 if row.get("skill_triggered") else 0.0 for row in improved_rows]),
        "improved_mean_resource_views": avg([num(row.get("resource_view_count")) for row in improved_rows]),
        "improved_resource_families": dict(sorted(Counter(resource_family(path) for path in improved_resources).items())),
        "improved_top_resources": Counter(improved_resources).most_common(12),
        "improved_examples": improved[:20],
        "regressed_examples": regressed[:20],
    }


def fmt(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def build_report(
    main_root: Path,
    ablation_root: Path | None,
    resource_subset_root: Path | None,
) -> dict[str, Any]:
    report: dict[str, Any] = {"main_root": str(main_root), "main": {}, "flips": {}}
    for method in MAIN_METHODS:
        report["main"][method] = {}
        for bench in BENCHES:
            report["main"][method][bench] = summarize_run(run_dir(main_root, method, bench), bench)
    for method in ("skill_fair", "skill_operational"):
        report["flips"][method] = {}
        for bench in BENCHES:
            report["flips"][method][bench] = flip_summary(run_dir(main_root, "baseline", bench), run_dir(main_root, method, bench))
    if ablation_root is not None:
        report["ablation_root"] = str(ablation_root)
        report["ablations"] = {}
        for method in ABLATION_METHODS:
            report["ablations"][method] = {}
            for bench in BENCHES:
                report["ablations"][method][bench] = summarize_run(run_dir(ablation_root, method, bench), bench)
    if resource_subset_root is not None:
        report["resource_subset_root"] = str(resource_subset_root)
        report["resource_subset_50"] = {}
        for method in RESOURCE_SUBSET_METHODS:
            report["resource_subset_50"][method] = {}
            for bench in BENCHES:
                report["resource_subset_50"][method][bench] = summarize_run(run_dir(resource_subset_root, method, bench), bench)
    return report


def markdown(report: dict[str, Any]) -> str:
    lines = ["# Skill-RM Rebuttal Stats", ""]
    lines.append(f"Main root: `{report['main_root']}`")
    if report.get("ablation_root"):
        lines.append(f"Ablation root: `{report['ablation_root']}`")
    if report.get("resource_subset_root"):
        lines.append(f"Resource subset root: `{report['resource_subset_root']}`")
    lines.extend(["", "## Main Runs", "", "| Method | Bench | Metric acc | Rows | Latency | Trigger | Res views | Tool calls | Python | Steps |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for method, benches in report["main"].items():
        for bench, item in benches.items():
            lines.append(
                "| "
                + " | ".join(
                    [
                        method,
                        bench,
                        fmt(item["metric_accuracy"]),
                        fmt(item["completed"]),
                        fmt(item["mean_latency_sec"]),
                        fmt(item["skill_trigger_rate"]),
                        fmt(item["mean_resource_views"]),
                        fmt(item["mean_tool_calls"]),
                        fmt(item["mean_python_calls"]),
                        fmt(item["mean_agent_steps"]),
                    ]
                )
                + " |"
            )
    lines.extend(["", "## Resource Families", ""])
    for method, benches in report["main"].items():
        for bench, item in benches.items():
            counts = item.get("resource_family_counts") or {}
            if counts:
                lines.append(f"- `{method}/{bench}`: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    lines.extend(["", "## Flip Analysis", "", "| Method | Bench | Common | Baseline wrong -> method correct | Baseline correct -> method wrong | Trigger on improved | Res views on improved |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for method, benches in report["flips"].items():
        for bench, item in benches.items():
            lines.append(
                "| "
                + " | ".join(
                    [
                        method,
                        bench,
                        fmt(item["common"]),
                        fmt(item["improved_count"]),
                        fmt(item["regressed_count"]),
                        fmt(item["improved_skill_trigger_rate"]),
                        fmt(item["improved_mean_resource_views"]),
                    ]
                )
                + " |"
            )
    if report.get("ablations"):
        lines.extend(["", "## Ablations", "", "| Method | Bench | Metric acc | Rows | Latency | Tool calls | Python calls |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
        for method, benches in report["ablations"].items():
            for bench, item in benches.items():
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            method,
                            bench,
                            fmt(item["metric_accuracy"]),
                            fmt(item["completed"]),
                            fmt(item["mean_latency_sec"]),
                            fmt(item["mean_tool_calls"]),
                            fmt(item["mean_python_calls"]),
                        ]
                    )
                    + " |"
                )
    if report.get("resource_subset_50"):
        lines.extend(
            [
                "",
                "## 50% Resource Subset Ablation",
                "",
                "| Method | Bench | Metric acc | Delta vs full skill_fair | Rows | Trigger | Res views | Tool calls | Python calls | Latency |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        full = report.get("main", {}).get("skill_fair", {})
        for method, benches in report["resource_subset_50"].items():
            for bench, item in benches.items():
                base_acc = (full.get(bench) or {}).get("metric_accuracy")
                acc = item.get("metric_accuracy")
                delta = acc - base_acc if acc is not None and base_acc is not None else None
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            method,
                            bench,
                            fmt(acc),
                            fmt(delta),
                            fmt(item["completed"]),
                            fmt(item["skill_trigger_rate"]),
                            fmt(item["mean_resource_views"]),
                            fmt(item["mean_tool_calls"]),
                            fmt(item["mean_python_calls"]),
                            fmt(item["mean_latency_sec"]),
                        ]
                    )
                    + " |"
                )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-root", required=True, help="e.g. outputs/paper_main/qwen35_27b")
    parser.add_argument("--ablation-root", help="e.g. outputs/ablations/qwen35_27b")
    parser.add_argument("--resource-subset-root", help="e.g. outputs/resource_subset_50/qwen35_27b")
    parser.add_argument("--out-dir", default="rebuttal_stats")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = build_report(
        Path(args.main_root),
        Path(args.ablation_root) if args.ablation_root else None,
        Path(args.resource_subset_root) if args.resource_subset_root else None,
    )
    (out_dir / "rebuttal_stats.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "rebuttal_stats.md").write_text(markdown(report), encoding="utf-8")
    print(f"Wrote {out_dir / 'rebuttal_stats.md'}")


if __name__ == "__main__":
    main()
