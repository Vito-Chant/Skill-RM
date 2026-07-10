#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


CHOICES = {
    "resource_relevance": {"relevant", "partly_relevant", "irrelevant", "no_resource_used"},
    "evidence_faithfulness": {"faithful", "partly_faithful", "unfaithful", "not_assessable"},
    "verdict_supported": {"yes", "partly", "no", "not_assessable"},
    "error_type": {"none", "resource_selection", "resource_use", "reasoning", "aggregation", "final_mapping", "other"},
}
FORBIDDEN_RESULT_KEYS = {
    "baseline_score",
    "gold",
    "gold_label",
    "method",
    "sample_id",
    "sampling_category",
    "skill_score",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSONL in {path}:{lineno}: {exc}") from exc
            if not isinstance(value, dict):
                raise RuntimeError(f"Expected an object in {path}:{lineno}")
            rows.append(value)
    return rows


def index_unique(rows: list[dict[str, Any]], path: Path) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        audit_id = str(row.get("audit_id") or "").strip()
        if not audit_id:
            raise RuntimeError(f"Missing audit_id in {path}")
        if audit_id in indexed:
            raise RuntimeError(f"Duplicate audit_id in {path}: {audit_id}")
        indexed[audit_id] = row
    return indexed


def validate(
    samples_path: Path,
    results_path: Path,
    *,
    expected_count: int,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    samples = index_unique(load_jsonl(samples_path), samples_path)
    results = index_unique(load_jsonl(results_path), results_path)
    if len(samples) != expected_count:
        raise RuntimeError(f"Expected {expected_count} audit samples, found {len(samples)}")
    missing = sorted(set(samples) - set(results))
    unknown = sorted(set(results) - set(samples))
    if missing or unknown:
        raise RuntimeError(f"Audit ID mismatch: missing={missing}, unknown={unknown}")

    benchmarks: dict[str, str] = {}
    ordered: list[dict[str, Any]] = []
    for audit_id in samples:
        sample = samples[audit_id]
        result = results[audit_id]
        benchmark = str(sample.get("benchmark") or "unknown")
        benchmarks[audit_id] = benchmark
        forbidden = sorted(FORBIDDEN_RESULT_KEYS & set(result))
        if forbidden:
            raise RuntimeError(f"{audit_id}: result contains blinded fields: {forbidden}")
        for field, allowed in CHOICES.items():
            value = result.get(field)
            if value not in allowed:
                raise RuntimeError(f"{audit_id}: invalid {field}={value!r}")
        auditability = result.get("auditability")
        if isinstance(auditability, bool) or not isinstance(auditability, int) or not 1 <= auditability <= 5:
            raise RuntimeError(f"{audit_id}: auditability must be an integer from 1 to 5")
        reason = result.get("brief_reason")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 1000:
            raise RuntimeError(f"{audit_id}: brief_reason must contain 1-1000 characters")
        ordered.append(result)
    return ordered, benchmarks


def group_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        **{
            f"{field}_counts": dict(sorted(Counter(str(row[field]) for row in rows).items()))
            for field in CHOICES
        },
        "mean_auditability": mean(int(row["auditability"]) for row in rows) if rows else None,
    }


def summarize(rows: list[dict[str, Any]], benchmarks: dict[str, str]) -> dict[str, Any]:
    by_benchmark: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_benchmark.setdefault(benchmarks[str(row["audit_id"])], []).append(row)
    return {
        "evaluation_type": "gold-label and paired-outcome-blinded model-based trace audit; not method-blinded or human evaluation",
        "overall": group_summary(rows),
        "by_benchmark": {
            benchmark: group_summary(items)
            for benchmark, items in sorted(by_benchmark.items())
        },
    }


def favorable(counts: dict[str, int], labels: tuple[str, ...]) -> int:
    return sum(int(counts.get(label) or 0) for label in labels)


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Model-Based Trace Audit Summary",
        "",
        "This audit hides gold labels, paired outcomes, and sampling categories. It is not method-blinded or a human evaluation.",
        "",
        "| Benchmark | N | Relevant/partly | Faithful/partly | Supported/partly | Mean auditability | No error |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    groups = {"overall": report["overall"], **report["by_benchmark"]}
    for benchmark, item in groups.items():
        lines.append(
            f"| {benchmark} | {item['n']} | "
            f"{favorable(item['resource_relevance_counts'], ('relevant', 'partly_relevant'))} | "
            f"{favorable(item['evidence_faithfulness_counts'], ('faithful', 'partly_faithful'))} | "
            f"{favorable(item['verdict_supported_counts'], ('yes', 'partly'))} | "
            f"{item['mean_auditability']:.2f} | "
            f"{int(item['error_type_counts'].get('none') or 0)} |"
        )
    lines.extend(["", "Full category counts are in `trace_model_audit_summary.json`.", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and summarize the blinded Codex trace audit.")
    parser.add_argument("--samples", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--expected-count", type=int, default=30)
    args = parser.parse_args()
    samples_path = Path(args.samples)
    results_path = Path(args.results)
    out_dir = Path(args.out_dir)
    rows, benchmarks = validate(samples_path, results_path, expected_count=args.expected_count)
    report = summarize(rows, benchmarks)
    report["input_samples_sha256"] = file_sha256(samples_path)
    report["audit_results_sha256"] = file_sha256(results_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trace_model_audit_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "trace_model_audit_summary.md").write_text(markdown(report), encoding="utf-8")
    print(f"Validated {len(rows)} model-audit rows and wrote {out_dir / 'trace_model_audit_summary.md'}")


if __name__ == "__main__":
    main()
