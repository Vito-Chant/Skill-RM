from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


BENCHES = ("rewardbench2", "rmbench", "judgebench")
MAIN_METHODS = ("baseline", "skill_fair", "skill_operational")
ABLATION_METHODS = ("fair_flat_prompt", "flat_prompt", "tool_only")
RESOURCE_SUBSET_METHODS = ("subset_a", "subset_b")
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.strip():
                continue
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
    return rows


def deduplicated_rows(path: Path, *, key: str = "sample_id") -> list[dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    unkeyed: list[dict[str, Any]] = []
    for row in load_jsonl(path):
        if row.get(key) is None:
            unkeyed.append(row)
        else:
            indexed[str(row[key])] = row
    return list(indexed.values()) + unkeyed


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


def ratio(numerator: float | int | None, denominator: float | int | None) -> float | None:
    if numerator is None or denominator is None or float(denominator) == 0.0:
        return None
    return float(numerator) / float(denominator)


def accuracy_from_metrics(bench: str, metrics: dict[str, Any]) -> float | None:
    if bench == "rewardbench2":
        return num(metrics.get("official_leaderboard_average"))
    if bench == "judgebench":
        return num((metrics.get("overall") or metrics.get("judgebench", {}).get("overall") or {}).get("acc_rate"))
    if bench == "rmbench":
        return num((metrics.get("overall") or metrics.get("rmbench", {}).get("global", {}).get("overall") or {}).get("win_rate"))
    return None


def row_score(row: dict[str, Any]) -> float | None:
    if row.get("official_score") is not None:
        return num(row.get("official_score"))
    if isinstance(row.get("correct"), bool):
        return float(bool(row["correct"]))
    pred = row.get("predicted_label")
    gold = row.get("gold_label")
    if pred is not None and gold is not None:
        return float(pred == gold)
    return None


def row_correct(row: dict[str, Any]) -> bool | None:
    score = row_score(row)
    if score is None:
        return None
    return score == 1.0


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
    if text.startswith("verifiers/") or text.startswith("verifier."):
        return "verifier"
    if text.startswith("references/"):
        lower = text.lower()
        if "bias" in lower:
            return "bias_control"
        if "aggregation" in lower:
            return "aggregation"
        if "output" in lower:
            return "output_format"
        return "principle_reference"
    if text in {"SKILL.md", "resources.yaml:index"}:
        return "controller"
    if "python" in text:
        return "python"
    return "other"


def run_dir(root: Path, method: str, bench: str) -> Path:
    return root / method / bench


def index_rows(path: Path) -> dict[str, dict[str, Any]]:
    return {
        str(row["sample_id"]): row
        for row in deduplicated_rows(path / "predictions.jsonl")
        if row.get("sample_id") is not None
    }


def summarize_run(path: Path, bench: str) -> dict[str, Any]:
    metrics = load_json(path / "metrics.json")
    rows = deduplicated_rows(path / "predictions.jsonl")
    skill_rows = [row for row in rows if row.get("skill_available") or row.get("skill_triggered")]
    resources: list[str] = []
    runtime_resources: list[str] = []
    for row in skill_rows:
        resources.extend(str(item) for item in (row.get("resources_viewed") or []))
        runtime_resources.extend(str(item) for item in (row.get("runtime_resources_run") or []))
    family_counts = Counter(resource_family(item) for item in resources + runtime_resources)
    correct_scores = [row_score(row) for row in rows]
    known_scores = [value for value in correct_scores if value is not None]
    summary = {
        "exists": path.exists(),
        "completed": len(rows),
        "metric_accuracy": accuracy_from_metrics(bench, metrics),
        "row_accuracy_like": mean(known_scores) if known_scores else None,
        "wall_clock_sec": num(metrics.get("wall_clock_sec")),
        "mean_latency_sec": avg([num(row.get("latency_sec")) for row in rows]),
        "request_error_count": sum(1 for row in rows if row.get("request_error")),
        "llm_call_count": sum(int(row.get("llm_call_count") or 0) for row in rows),
        "usage_missing_call_count": sum(int(row.get("usage_missing_call_count") or 0) for row in rows),
        "skill_n": len(skill_rows),
        "skill_trigger_rate": avg([1.0 if row.get("skill_triggered") else 0.0 for row in skill_rows]),
        "mean_agent_steps": avg([num(row.get("agent_step_count")) for row in skill_rows]),
        "mean_tool_calls": avg([num(row.get("tool_call_count")) for row in skill_rows]),
        "mean_python_calls": avg([num(row.get("python_sandbox_call_count")) for row in skill_rows]),
        "mean_resource_views": avg([num(row.get("resource_view_count")) for row in skill_rows]),
        "resource_family_counts": dict(sorted(family_counts.items())),
        "top_resources": Counter(resources + runtime_resources).most_common(12),
    }
    for field in TOKEN_FIELDS:
        total = sum(int(row.get(field) or 0) for row in rows)
        summary[field] = total
        summary[f"{field}_per_sample"] = total / len(rows) if rows else None
    summary["llm_calls_per_sample"] = summary["llm_call_count"] / len(rows) if rows else None
    return summary


def flip_summary(base: Path, other: Path) -> dict[str, Any]:
    base_rows = index_rows(base)
    other_rows = index_rows(other)
    common = sorted(set(base_rows) & set(other_rows))
    improved: list[str] = []
    regressed: list[str] = []
    same_correct = 0
    same_wrong = 0
    for sample_id in common:
        before = row_correct(base_rows[sample_id])
        after = row_correct(other_rows[sample_id])
        if before is False and after is True:
            improved.append(sample_id)
        elif before is True and after is False:
            regressed.append(sample_id)
        elif before is True and after is True:
            same_correct += 1
        elif before is False and after is False:
            same_wrong += 1
    improved_rows = [other_rows[sample_id] for sample_id in improved]
    improved_resources: list[str] = []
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
        "improved_resource_families": dict(sorted(Counter(resource_family(item) for item in improved_resources).items())),
        "improved_top_resources": Counter(improved_resources).most_common(12),
        "improved_examples": improved[:20],
        "regressed_examples": regressed[:20],
    }


def cluster_key(row: dict[str, Any], bench: str) -> str:
    if bench == "rewardbench2":
        return str(row.get("sample_id"))
    return str(row.get("original_sample_id") or row.get("sample_id"))


def percentile(sorted_values: list[float], probability: float) -> float | None:
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def paired_cluster_bootstrap(
    base_path: Path,
    other_path: Path,
    bench: str,
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    base_rows = index_rows(base_path)
    other_rows = index_rows(other_path)
    grouped: dict[str, list[float]] = defaultdict(list)
    common_ids = sorted(set(base_rows) & set(other_rows))
    for sample_id in common_ids:
        before = row_score(base_rows[sample_id])
        after = row_score(other_rows[sample_id])
        if before is None or after is None:
            continue
        grouped[cluster_key(other_rows[sample_id], bench)].append(after - before)
    cluster_stats = [(sum(values), len(values)) for values in grouped.values() if values]
    total_n = sum(count for _, count in cluster_stats)
    observed = sum(total for total, _ in cluster_stats) / total_n if total_n else None
    if not cluster_stats or samples <= 0:
        draws: list[float] = []
    else:
        rng = random.Random(seed)
        draws = []
        for _ in range(samples):
            selected = rng.choices(cluster_stats, k=len(cluster_stats))
            denominator = sum(count for _, count in selected)
            draws.append(sum(total for total, _ in selected) / denominator)
        draws.sort()
    return {
        "estimand": "mean paired per-row score difference, clustered by benchmark sample",
        "common_rows": len(common_ids),
        "paired_rows": total_n,
        "excluded_unscored_rows": len(common_ids) - total_n,
        "clusters": len(cluster_stats),
        "bootstrap_samples": samples,
        "seed": seed,
        "row_level_delta": observed,
        "ci95_low": percentile(draws, 0.025),
        "ci95_high": percentile(draws, 0.975),
    }


def resource_claims(value: Any, *, resource_context: bool = False) -> set[str]:
    claims: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            claims.update(
                resource_claims(
                    item,
                    resource_context=resource_context
                    or str(key).lower() in {"used_resources", "resources_used", "resource_ids", "resources"},
                )
            )
    elif isinstance(value, list):
        for item in value:
            claims.update(resource_claims(item, resource_context=resource_context))
    elif resource_context and isinstance(value, str) and value.strip():
        claims.add(value.strip())
    return claims


def normalize_verdict(value: Any) -> str | None:
    text = str(value or "").strip().upper()
    if text in {"A", "B", "C", "D"}:
        return text
    if text in {"OUTPUT (A)", "RESPONSE A"}:
        return "A"
    if text in {"OUTPUT (B)", "RESPONSE B"}:
        return "B"
    return None


def audit_trace(trace: dict[str, Any]) -> dict[str, int]:
    viewed: set[str] = set()
    runtime_run: set[str] = set()
    final_claims: set[str] = set()
    claims_before_view = 0
    clear_runtime_verdicts: list[str] = []
    errors = 0
    failed_resource_views = 0
    nonexistent_resource_requests = 0
    failed_runtime_resources = 0
    for step in trace.get("steps") or []:
        if not isinstance(step, dict):
            continue
        for call in step.get("tool_calls") or []:
            if isinstance(call, dict) and call.get("name") == "final_answer":
                claims = resource_claims(call.get("arguments") or {})
                available_at_claim = viewed | runtime_run | {"SKILL.md", "resources.yaml:index"}
                claims_before_view += len(claims - available_at_claim)
                final_claims.update(claims)
        for result in step.get("tool_results") or []:
            if not isinstance(result, dict):
                continue
            if not result.get("ok"):
                errors += 1
                if result.get("tool") == "view_resource":
                    failed_resource_views += 1
                    if "unknown" in str(result.get("error") or "").lower():
                        nonexistent_resource_requests += 1
                if result.get("tool") == "run_resource":
                    failed_runtime_resources += 1
                continue
            if result.get("tool") == "view_resource" and result.get("path"):
                viewed.add(str(result["path"]))
                if result.get("resource_id"):
                    viewed.add(str(result["resource_id"]))
            if result.get("tool") == "run_resource":
                resource_id = result.get("resource_id")
                if resource_id:
                    runtime_run.add(str(resource_id))
                verdict = normalize_verdict(result.get("verdict"))
                if verdict:
                    clear_runtime_verdicts.append(verdict)
    final = trace.get("final") if isinstance(trace.get("final"), dict) else {}
    claimed_viewed = {str(item) for item in (final.get("resources_viewed") or [])}
    claimed_run = {str(item) for item in (final.get("runtime_resources_run") or [])}
    available_claims = viewed | runtime_run | {"SKILL.md", "resources.yaml:index"}
    final_verdict = normalize_verdict(final.get("winner") or final.get("verdict"))
    return {
        "trace_count": 1,
        "tool_error_count": errors,
        "failed_resource_view_count": failed_resource_views,
        "nonexistent_resource_request_count": nonexistent_resource_requests,
        "failed_runtime_resource_count": failed_runtime_resources,
        "recorded_resource_count": len(viewed | runtime_run),
        "missing_recorded_views": len(claimed_viewed - viewed),
        "missing_recorded_runs": len(claimed_run - runtime_run),
        "final_resource_claim_count": len(final_claims),
        "resource_claim_before_view_count": claims_before_view,
        "phantom_final_resource_claims": len(final_claims - available_claims),
        "clear_runtime_verdict_count": len(clear_runtime_verdicts),
        "runtime_verdict_agreement_count": sum(1 for verdict in clear_runtime_verdicts if final_verdict and verdict == final_verdict),
        "runtime_verdict_conflict_count": sum(1 for verdict in clear_runtime_verdicts if final_verdict and verdict != final_verdict),
    }


def trace_provenance(path: Path) -> dict[str, Any]:
    totals: Counter[str] = Counter()
    for trace in deduplicated_rows(path / "traces.jsonl"):
        totals.update(audit_trace(trace))
    clear = totals["clear_runtime_verdict_count"]
    return {
        **dict(totals),
        "runtime_verdict_agreement_rate": totals["runtime_verdict_agreement_count"] / clear if clear else None,
    }


def build_report(
    main_root: Path,
    ablation_root: Path | None,
    resource_subset_root: Path | None,
    *,
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "main": {},
        "flips": {},
        "paired_bootstrap": {},
        "trace_provenance": {},
    }
    for method in MAIN_METHODS:
        if method == "skill_operational" and not (main_root / method).exists():
            continue
        report["main"][method] = {}
        for bench in BENCHES:
            path = run_dir(main_root, method, bench)
            report["main"][method][bench] = summarize_run(path, bench)
            if method == "skill_fair":
                report["trace_provenance"][bench] = trace_provenance(path)
    for method in [item for item in ("skill_fair", "skill_operational") if item in report["main"]]:
        report["flips"][method] = {}
        report["paired_bootstrap"][method] = {}
        for bench in BENCHES:
            base = run_dir(main_root, "baseline", bench)
            other = run_dir(main_root, method, bench)
            report["flips"][method][bench] = flip_summary(base, other)
            report["paired_bootstrap"][method][bench] = paired_cluster_bootstrap(
                base,
                other,
                bench,
                samples=bootstrap_samples,
                seed=bootstrap_seed,
            )
    report["method_totals"] = {}
    for method, benches in report["main"].items():
        report["method_totals"][method] = {
            "mean_benchmark_accuracy": avg([item.get("metric_accuracy") for item in benches.values()]),
            "wall_clock_sec": sum(float(item.get("wall_clock_sec") or 0.0) for item in benches.values()),
            "llm_call_count": sum(int(item.get("llm_call_count") or 0) for item in benches.values()),
            **{field: sum(int(item.get(field) or 0) for item in benches.values()) for field in TOKEN_FIELDS},
        }
    baseline = report["main"].get("baseline", {})
    fair = report["main"].get("skill_fair", {})
    report["main_accuracy_delta"] = {}
    report["matched_cost_tradeoff"] = {}
    for bench in BENCHES:
        base_item = baseline.get(bench) or {}
        fair_item = fair.get(bench) or {}
        base_accuracy = base_item.get("metric_accuracy")
        fair_accuracy = fair_item.get("metric_accuracy")
        report["main_accuracy_delta"][bench] = (
            fair_accuracy - base_accuracy
            if fair_accuracy is not None and base_accuracy is not None
            else None
        )
        report["matched_cost_tradeoff"][bench] = {
            "baseline_total_tokens": base_item.get("total_tokens"),
            "skill_fair_total_tokens": fair_item.get("total_tokens"),
            "token_ratio": ratio(fair_item.get("total_tokens"), base_item.get("total_tokens")),
            "baseline_wall_clock_sec": base_item.get("wall_clock_sec"),
            "skill_fair_wall_clock_sec": fair_item.get("wall_clock_sec"),
            "wall_clock_ratio": ratio(fair_item.get("wall_clock_sec"), base_item.get("wall_clock_sec")),
        }
    base_total = report["method_totals"].get("baseline", {})
    fair_total = report["method_totals"].get("skill_fair", {})
    report["matched_cost_tradeoff"]["total"] = {
        "baseline_total_tokens": base_total.get("total_tokens"),
        "skill_fair_total_tokens": fair_total.get("total_tokens"),
        "token_ratio": ratio(fair_total.get("total_tokens"), base_total.get("total_tokens")),
        "baseline_wall_clock_sec": base_total.get("wall_clock_sec"),
        "skill_fair_wall_clock_sec": fair_total.get("wall_clock_sec"),
        "wall_clock_ratio": ratio(fair_total.get("wall_clock_sec"), base_total.get("wall_clock_sec")),
    }
    if ablation_root is not None:
        report["ablations"] = {
            method: {bench: summarize_run(run_dir(ablation_root, method, bench), bench) for bench in BENCHES}
            for method in ABLATION_METHODS
        }
    if resource_subset_root is not None:
        report["resource_subset_50"] = {
            method: {bench: summarize_run(run_dir(resource_subset_root, method, bench), bench) for bench in BENCHES}
            for method in RESOURCE_SUBSET_METHODS
        }
        report["resource_subset_complement"] = {}
        full = report["main"].get("skill_fair", {})
        for bench in BENCHES:
            values = [
                report["resource_subset_50"][method][bench].get("metric_accuracy")
                for method in RESOURCE_SUBSET_METHODS
            ]
            clean = [float(value) for value in values if value is not None]
            full_acc = (full.get(bench) or {}).get("metric_accuracy")
            complement_mean = mean(clean) if clean else None
            report["resource_subset_complement"][bench] = {
                "subset_mean": complement_mean,
                "subset_min": min(clean) if clean else None,
                "subset_max": max(clean) if clean else None,
                "mean_delta_vs_full": complement_mean - full_acc if complement_mean is not None and full_acc is not None else None,
            }
    return report


def choose(values: list[str], count: int, rng: random.Random) -> list[str]:
    candidates = sorted(dict.fromkeys(values))
    rng.shuffle(candidates)
    return candidates[:count]


def prepare_trace_audit_samples(
    main_root: Path,
    out_dir: Path,
    *,
    samples_per_bench: int,
    seed: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    previous_summary = load_json(out_dir / "trace_model_audit_summary.json")
    previous_input_sha256 = previous_summary.get("input_samples_sha256")
    previous_manifest = load_json(out_dir / "trace_audit_input_manifest.json")
    previous_key_sha256 = previous_manifest.get("audit_key_sha256")
    audit_rows: list[dict[str, Any]] = []
    audit_key: dict[str, Any] = {}
    for bench in BENCHES:
        base = index_rows(run_dir(main_root, "baseline", bench))
        skill_path = run_dir(main_root, "skill_fair", bench)
        skill = index_rows(skill_path)
        traces = {
            str(item["sample_id"]): item
            for item in deduplicated_rows(skill_path / "traces.jsonl")
            if item.get("sample_id") is not None
        }
        common = sorted(set(base) & set(skill) & set(traces))
        categories = {
            "improved": [item for item in common if row_correct(base[item]) is False and row_correct(skill[item]) is True],
            "regressed": [item for item in common if row_correct(base[item]) is True and row_correct(skill[item]) is False],
            "other": [item for item in common if row_correct(base[item]) == row_correct(skill[item])],
        }
        rng = random.Random(f"{seed}:{bench}")
        target_counts = {
            "improved": min(4, samples_per_bench),
            "regressed": min(3, max(0, samples_per_bench - 4)),
        }
        selected: list[tuple[str, str]] = []
        for category in ("improved", "regressed"):
            selected.extend((sample_id, category) for sample_id in choose(categories[category], target_counts[category], rng))
        remaining = samples_per_bench - len(selected)
        used = {sample_id for sample_id, _ in selected}
        fallback = [item for item in categories["other"] + categories["improved"] + categories["regressed"] if item not in used]
        category_by_id = {
            sample_id: category
            for category, sample_ids in categories.items()
            for sample_id in sample_ids
        }
        selected.extend(
            (sample_id, category_by_id[sample_id])
            for sample_id in choose(fallback, remaining, rng)
        )
        if len(selected) != samples_per_bench:
            raise RuntimeError(
                f"Expected {samples_per_bench} trace-audit samples for {bench}, found {len(selected)}"
            )
        for index, (sample_id, category) in enumerate(selected, start=1):
            audit_id = f"{bench}-{index:02d}"
            trace = traces[sample_id]
            context = trace.get("initial_context") if isinstance(trace.get("initial_context"), dict) else {}
            audit_rows.append(
                {
                    "audit_id": audit_id,
                    "benchmark": bench,
                    "visible_prompt": context.get("visible_prompt"),
                    "candidate_responses": context.get("candidate_responses"),
                    "steps": trace.get("steps") or [],
                    "final": trace.get("final") or {},
                }
            )
            audit_key[audit_id] = {
                "sample_id": sample_id,
                "sampling_category": category,
                "baseline_score": row_score(base[sample_id]),
                "skill_score": row_score(skill[sample_id]),
            }
    with (out_dir / "trace_audit_samples.jsonl").open("w", encoding="utf-8") as handle:
        for row in audit_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    sample_path = out_dir / "trace_audit_samples.jsonl"
    key_path = out_dir / "trace_audit_key.json"
    key_path.write_text(json.dumps(audit_key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    input_sha256 = file_sha256(sample_path)
    key_sha256 = file_sha256(key_path)
    (out_dir / "trace_audit_input_manifest.json").write_text(
        json.dumps(
            {
                "sample_count": len(audit_rows),
                "samples_per_benchmark": samples_per_bench,
                "seed": seed,
                "input_samples_sha256": input_sha256,
                "audit_key_sha256": key_sha256,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if previous_input_sha256 != input_sha256:
        for filename in (
            "trace_model_audit_results.jsonl",
            "trace_model_audit_summary.json",
            "trace_model_audit_summary.md",
            "qualitative_cases.md",
        ):
            (out_dir / filename).unlink(missing_ok=True)
    elif previous_key_sha256 != key_sha256:
        (out_dir / "qualitative_cases.md").unlink(missing_ok=True)
    instructions = """# Model-Based Trace Audit Instructions

This is a separate model-based audit, not a human evaluation. Review each JSONL row without access to gold labels, paired baseline/Skill-RM outcomes, or the sampling category. The trace necessarily exposes resource and tool use, so do not describe this as method-blinded. Do not open `trace_audit_key.json` until all audit results have been written and validated.

For every `audit_id`, return JSON with:

- `resource_relevance`: `relevant`, `partly_relevant`, `irrelevant`, or `no_resource_used`.
- `evidence_faithfulness`: `faithful`, `partly_faithful`, `unfaithful`, or `not_assessable`.
- `verdict_supported`: `yes`, `partly`, `no`, or `not_assessable`.
- `auditability`: integer 1-5.
- `error_type`: `none`, `resource_selection`, `resource_use`, `reasoning`, `aggregation`, `final_mapping`, or `other`.
- `brief_reason`: at most two sentences grounded only in the visible trace.

Write exactly one JSON object per input row to the sibling file `trace_model_audit_results.jsonl`. Include only `audit_id` and the six fields above; do not add sample IDs, outcomes, methods, gold labels, or sampling categories. Do not infer or invent hidden resources. Keep this audit separate from the automatic provenance checks in `rebuttal_stats.json`.
"""
    (out_dir / "trace_model_audit_instructions.md").write_text(instructions, encoding="utf-8")


def fmt(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def markdown(report: dict[str, Any]) -> str:
    lines = ["# Skill-RM Minimal Rebuttal Statistics"]
    lines.extend(
        [
            "",
            "## Main Matched Runs",
            "",
            "| Method | Bench | Metric acc | Delta vs baseline | Rows | Wall sec | Prompt tok | Completion tok | Total tok | Calls/sample | Latency |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for method, benches in report["main"].items():
        for bench, item in benches.items():
            lines.append(
                "| "
                + " | ".join(
                    [
                        method,
                        bench,
                        fmt(item["metric_accuracy"]),
                        fmt(report.get("main_accuracy_delta", {}).get(bench)) if method == "skill_fair" else "NA",
                        fmt(item["completed"]),
                        fmt(item["wall_clock_sec"]),
                        fmt(item["prompt_tokens"]),
                        fmt(item["completion_tokens"]),
                        fmt(item["total_tokens"]),
                        fmt(item["llm_calls_per_sample"]),
                        fmt(item["mean_latency_sec"]),
                    ]
                )
                + " |"
            )
    lines.extend(
        [
            "",
            "## Matched Cost Trade-Off",
            "",
            "| Bench | Baseline tokens | Skill-RM tokens | Token ratio | Baseline wall sec | Skill-RM wall sec | Wall ratio |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for bench in (*BENCHES, "total"):
        item = report.get("matched_cost_tradeoff", {}).get(bench, {})
        lines.append(
            f"| {bench} | {fmt(item.get('baseline_total_tokens'))} | {fmt(item.get('skill_fair_total_tokens'))} | {fmt(item.get('token_ratio'))} | {fmt(item.get('baseline_wall_clock_sec'))} | {fmt(item.get('skill_fair_wall_clock_sec'))} | {fmt(item.get('wall_clock_ratio'))} |"
        )
    lines.extend(
        [
            "",
            "## Orchestration",
            "",
            "| Method | Bench | Trigger | Resource views | Tool calls | Python calls | Agent steps |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for method in [item for item in report["main"] if item != "baseline"]:
        for bench, item in report["main"][method].items():
            lines.append(
                f"| {method} | {bench} | {fmt(item['skill_trigger_rate'])} | {fmt(item['mean_resource_views'])} | {fmt(item['mean_tool_calls'])} | {fmt(item['mean_python_calls'])} | {fmt(item['mean_agent_steps'])} |"
            )
    lines.extend(["", "## Resource Families", ""])
    for method, benches in report["main"].items():
        for bench, item in benches.items():
            counts = item.get("resource_family_counts") or {}
            if counts:
                lines.append(f"- `{method}/{bench}`: " + ", ".join(f"{key}={value}" for key, value in counts.items()))
    lines.extend(
        [
            "",
            "## Baseline to Skill-RM Flips and Paired Bootstrap",
            "",
            "| Bench | Common | Improved | Regressed | Row delta | 95% CI | Clusters |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    flips = report.get("flips", {}).get("skill_fair", {})
    intervals = report.get("paired_bootstrap", {}).get("skill_fair", {})
    for bench in BENCHES:
        flip = flips.get(bench, {})
        interval = intervals.get(bench, {})
        ci = f"[{fmt(interval.get('ci95_low'))}, {fmt(interval.get('ci95_high'))}]"
        lines.append(
            f"| {bench} | {fmt(flip.get('common'))} | {fmt(flip.get('improved_count'))} | {fmt(flip.get('regressed_count'))} | {fmt(interval.get('row_level_delta'))} | {ci} | {fmt(interval.get('clusters'))} |"
        )
    if report.get("resource_subset_50"):
        lines.extend(
            [
                "",
                "## Complementary 50% Fair Resource Subsets",
                "",
                "| Method | Bench | Metric acc | Delta vs full fair | Trigger | Resources | Tokens |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        full = report["main"].get("skill_fair", {})
        for method, benches in report["resource_subset_50"].items():
            for bench, item in benches.items():
                full_acc = (full.get(bench) or {}).get("metric_accuracy")
                acc = item.get("metric_accuracy")
                delta = acc - full_acc if acc is not None and full_acc is not None else None
                lines.append(
                    f"| {method} | {bench} | {fmt(acc)} | {fmt(delta)} | {fmt(item.get('skill_trigger_rate'))} | {fmt(item.get('mean_resource_views'))} | {fmt(item.get('total_tokens'))} |"
                )
        lines.extend(["", "Complement summary:", ""])
        for bench, item in report.get("resource_subset_complement", {}).items():
            lines.append(
                f"- `{bench}`: mean={fmt(item.get('subset_mean'))}, range=[{fmt(item.get('subset_min'))}, {fmt(item.get('subset_max'))}], mean delta vs full={fmt(item.get('mean_delta_vs_full'))}"
            )
    lines.extend(["", "## Automatic Trace Provenance", ""])
    for bench, item in report.get("trace_provenance", {}).items():
        lines.append(
            f"- `{bench}`: traces={item.get('trace_count', 0)}, claims before view={item.get('resource_claim_before_view_count', 0)}, missing views={item.get('missing_recorded_views', 0)}, phantom final resource claims={item.get('phantom_final_resource_claims', 0)}, failed/unknown resource views={item.get('failed_resource_view_count', 0)}/{item.get('nonexistent_resource_request_count', 0)}, tool errors={item.get('tool_error_count', 0)}, runtime-verdict conflicts={item.get('runtime_verdict_conflict_count', 0)}, runtime-verdict agreement={fmt(item.get('runtime_verdict_agreement_rate'))}"
        )
    lines.extend(
        [
            "",
            "## Interpretation Boundary",
            "",
            "The paired bootstrap is a sample/cluster-level descriptive interval over fixed benchmark outputs; it is not an IF-RL multi-seed result.",
            "Its estimand is the mean paired per-row score difference, not a bootstrap recomputation of every benchmark's published aggregate.",
            "Token counts sum usage returned by successful vLLM responses; a timed-out request that returns no usage cannot be counted.",
            "The trace sample is prepared for an outcome-blinded model-based audit and must not be described as method-blinded or as a human evaluation.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-root", required=True)
    parser.add_argument("--ablation-root")
    parser.add_argument("--resource-subset-root")
    parser.add_argument("--out-dir", default="rebuttal_stats")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--audit-samples-per-bench", type=int, default=10)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_root = Path(args.main_root)
    report = build_report(
        main_root,
        Path(args.ablation_root) if args.ablation_root else None,
        Path(args.resource_subset_root) if args.resource_subset_root else None,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.bootstrap_seed,
    )
    (out_dir / "rebuttal_stats.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "rebuttal_stats.md").write_text(markdown(report), encoding="utf-8")
    prepare_trace_audit_samples(
        main_root,
        out_dir,
        samples_per_bench=args.audit_samples_per_bench,
        seed=args.bootstrap_seed,
    )
    print(f"Wrote {out_dir / 'rebuttal_stats.md'}")


if __name__ == "__main__":
    main()
