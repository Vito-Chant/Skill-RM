#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Any


BENCHES = ("rewardbench2", "rmbench", "judgebench")
SENSITIVE_KEYS = {
    "api_key",
    "ablation_root",
    "authorization",
    "base_url",
    "base_urls",
    "data_source",
    "data_sources",
    "endpoint",
    "endpoint_hosts",
    "endpoint_ports",
    "endpoints",
    "host",
    "hosts",
    "main_root",
    "output_dir",
    "port",
    "ports",
    "resource_subset_root",
    "run_root",
    "stats_root",
    "url",
    "urls",
}
URL_PATTERN = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
IPV4_PATTERN = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b")
HOST_ERROR_PATTERN = re.compile(r"host=(['\"])[^'\"]+\1", re.IGNORECASE)


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def scrub(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: "<redacted>" if str(key).lower() in SENSITIVE_KEYS else scrub(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [scrub(item) for item in value]
    if isinstance(value, str):
        value = URL_PATTERN.sub("<redacted-url>", value)
        value = IPV4_PATTERN.sub("<redacted-address>", value)
        return HOST_ERROR_PATTERN.sub("host='<redacted-host>'", value)
    return value


def deduplicated_count(path: Path, *, key: str = "sample_id") -> int:
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict) and row.get(key) is not None:
                rows[str(row[key])] = row
    return len(rows)


def expected_runs(main_root: Path, subset_root: Path) -> list[tuple[str, Path]]:
    runs: list[tuple[str, Path]] = []
    for method in ("baseline", "skill_fair"):
        for bench in BENCHES:
            runs.append((f"main/{method}/{bench}", main_root / method / bench))
    for subset in ("subset_a", "subset_b"):
        for bench in BENCHES:
            runs.append((f"resource_subset_50/{subset}/{bench}", subset_root / subset / bench))
    return runs


def has_primary_metric(name: str, metrics: dict[str, Any]) -> bool:
    if name.endswith("/rewardbench2"):
        return metrics.get("official_leaderboard_average") is not None
    overall = metrics.get("overall") if isinstance(metrics.get("overall"), dict) else {}
    if name.endswith("/judgebench"):
        return overall.get("acc_rate") is not None
    if name.endswith("/rmbench"):
        return overall.get("win_rate") is not None
    return False


def validate_runs(runs: list[tuple[str, Path]]) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    failures: list[str] = []
    for name, path in runs:
        predictions = path / "predictions.jsonl"
        metrics_path = path / "metrics.json"
        dataset_path = path / "dataset_summary.json"
        attempts_path = path / "run_attempts.jsonl"
        missing = [
            str(item)
            for item in (predictions, metrics_path, dataset_path, attempts_path)
            if not item.is_file()
        ]
        if missing:
            failures.append(f"{name}: missing {', '.join(missing)}")
            continue
        dataset = load_json(dataset_path)
        metrics = load_json(metrics_path)
        expected = int(dataset.get("n") or metrics.get("n") or 0)
        completed = deduplicated_count(predictions)
        request_errors = 0
        usage_missing_calls = 0
        uninstrumented_rows = 0
        zero_call_rows = 0
        with predictions.open("r", encoding="utf-8") as handle:
            latest: dict[str, dict[str, Any]] = {}
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if isinstance(row, dict) and row.get("sample_id") is not None:
                        latest[str(row["sample_id"])] = row
            request_errors = sum(
                1
                for row in latest.values()
                if row.get("request_error") or row.get("endpoint_failover_exhausted")
            )
            usage_missing_calls = sum(int(row.get("usage_missing_call_count") or 0) for row in latest.values())
            uninstrumented_rows = sum(1 for row in latest.values() if "llm_call_count" not in row)
            zero_call_rows = sum(1 for row in latest.values() if int(row.get("llm_call_count") or 0) <= 0)
        if expected <= 0 or completed != expected:
            failures.append(f"{name}: expected {expected} unique rows, found {completed}")
        if request_errors:
            failures.append(f"{name}: {request_errors} unresolved request errors")
        if uninstrumented_rows or usage_missing_calls or zero_call_rows:
            failures.append(
                f"{name}: token usage unavailable for {uninstrumented_rows} uninstrumented rows, "
                f"{zero_call_rows} zero-call rows, and {usage_missing_calls} calls"
            )
        if metrics.get("wall_clock_sec") is None:
            failures.append(f"{name}: wall_clock_sec is missing")
        if not has_primary_metric(name, metrics):
            failures.append(f"{name}: benchmark primary metric is missing")
        manifest.append(
            {
                "name": name,
                "path": str(path),
                "expected": expected,
                "completed": completed,
                "request_errors": request_errors,
                "usage_missing_calls": usage_missing_calls,
                "metric_accuracy_present": has_primary_metric(name, metrics),
            }
        )
    if failures:
        raise RuntimeError("Minimal rebuttal outputs are incomplete:\n- " + "\n- ".join(failures))
    return manifest


def write_scrubbed_json(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    value = json.loads(source.read_text(encoding="utf-8"))
    destination.write_text(json.dumps(scrub(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_scrubbed_jsonl(source: Path, destination: Path, *, deduplicate_key: str | None = None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    latest_line: dict[str, int] = {}
    if deduplicate_key is not None:
        with source.open("r", encoding="utf-8") as input_handle:
            for lineno, line in enumerate(input_handle):
                if not line.strip():
                    continue
                value = json.loads(line)
                if isinstance(value, dict) and value.get(deduplicate_key) is not None:
                    latest_line[str(value[deduplicate_key])] = lineno
    with source.open("r", encoding="utf-8") as input_handle, destination.open("w", encoding="utf-8") as output_handle:
        for lineno, line in enumerate(input_handle):
            if not line.strip():
                continue
            value = json.loads(line)
            if deduplicate_key is not None:
                if not isinstance(value, dict) or value.get(deduplicate_key) is None:
                    continue
                if latest_line[str(value[deduplicate_key])] != lineno:
                    continue
            output_handle.write(json.dumps(scrub(value), ensure_ascii=False) + "\n")


def copy_summary_files(
    root: Path,
    stats_root: Path,
    runs: list[tuple[str, Path]],
    manifest: list[dict[str, Any]],
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for filename in (
        "rebuttal_stats.md",
        "rebuttal_stats.json",
        "fair_resource_audit.md",
        "fair_resource_audit.json",
        "trace_model_audit_summary.md",
        "trace_model_audit_summary.json",
        "qualitative_cases.md",
    ):
        source = stats_root / filename
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = root / "stats" / filename
        if source.suffix == ".json":
            write_scrubbed_json(source, destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    for name, path in runs:
        for filename in ("metrics.json", "dataset_summary.json", "run_attempts.jsonl"):
            source = path / filename
            if not source.is_file():
                continue
            destination = root / "runs" / name / filename
            if source.suffix == ".jsonl":
                write_scrubbed_jsonl(source, destination)
            else:
                write_scrubbed_json(source, destination)
    public_manifest = [{**item, "path": item["name"]} for item in manifest]
    (root / "run_manifest.json").write_text(
        json.dumps(public_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for subset in ("subset_a", "subset_b"):
        metadata = Path(f"skills/reward_judge_fair_50pct_seed0_{subset}/SUBSET_METADATA.json")
        if metadata.is_file():
            write_scrubbed_json(metadata, root / "resource_subsets" / subset / "SUBSET_METADATA.json")


def copy_analysis_files(root: Path, stats_root: Path, runs: list[tuple[str, Path]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, path in runs:
        for filename in ("predictions.jsonl", "traces.jsonl"):
            source = path / filename
            if source.is_file():
                write_scrubbed_jsonl(
                    source,
                    root / "runs" / name / filename,
                    deduplicate_key="sample_id",
                )
    for filename in (
        "trace_audit_samples.jsonl",
        "trace_audit_input_manifest.json",
        "trace_audit_key.json",
        "trace_model_audit_instructions.md",
        "trace_model_audit_results.jsonl",
        "trace_model_audit_summary.json",
        "trace_model_audit_summary.md",
    ):
        source = stats_root / filename
        if not source.is_file():
            continue
        destination = root / "trace_audit" / filename
        if source.suffix == ".json":
            write_scrubbed_json(source, destination)
        elif source.suffix == ".jsonl":
            write_scrubbed_jsonl(source, destination)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)


def create_archive(source_dir: Path, archive: Path) -> None:
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(source_dir, arcname=source_dir.name)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_results(
    main_root: Path,
    subset_root: Path,
    stats_root: Path,
    out_dir: Path,
    *,
    model_key: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = expected_runs(main_root, subset_root)
    run_manifest = validate_runs(runs)
    required_model_audit = (
        stats_root / "trace_audit_samples.jsonl",
        stats_root / "trace_audit_input_manifest.json",
        stats_root / "trace_audit_key.json",
        stats_root / "trace_model_audit_instructions.md",
        stats_root / "trace_model_audit_results.jsonl",
        stats_root / "trace_model_audit_summary.json",
        stats_root / "trace_model_audit_summary.md",
        stats_root / "qualitative_cases.md",
    )
    missing_model_audit = [
        str(path)
        for path in required_model_audit
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing_model_audit:
        raise RuntimeError(
            "Model-based trace audit is incomplete; missing: " + ", ".join(missing_model_audit)
        )
    audit_summary = load_json(stats_root / "trace_model_audit_summary.json")
    audit_summary_count = int((audit_summary.get("overall") or {}).get("n") or 0)
    audit_sample_count = deduplicated_count(stats_root / "trace_audit_samples.jsonl", key="audit_id")
    audit_result_count = deduplicated_count(stats_root / "trace_model_audit_results.jsonl", key="audit_id")
    if (audit_summary_count, audit_sample_count, audit_result_count) != (30, 30, 30):
        raise RuntimeError(
            "Model-based trace audit must contain exactly 30 samples/results; "
            f"summary={audit_summary_count}, samples={audit_sample_count}, results={audit_result_count}"
        )
    current_input_sha256 = sha256(stats_root / "trace_audit_samples.jsonl")
    current_results_sha256 = sha256(stats_root / "trace_model_audit_results.jsonl")
    current_key_sha256 = sha256(stats_root / "trace_audit_key.json")
    input_manifest = load_json(stats_root / "trace_audit_input_manifest.json")
    if int(input_manifest.get("sample_count") or 0) != 30:
        raise RuntimeError("Trace-audit input manifest does not contain exactly 30 samples")
    if input_manifest.get("input_samples_sha256") != current_input_sha256:
        raise RuntimeError("Trace-audit input manifest does not match the current samples")
    if input_manifest.get("audit_key_sha256") != current_key_sha256:
        raise RuntimeError("Trace-audit input manifest does not match the current audit key")
    if audit_summary.get("input_samples_sha256") != current_input_sha256:
        raise RuntimeError("Model-audit summary does not match the current trace-audit input")
    if audit_summary.get("audit_results_sha256") != current_results_sha256:
        raise RuntimeError("Model-audit summary does not match the current model-audit results")
    summary_archive = out_dir / f"skillrm_rebuttal_summary_{model_key}.tar.gz"
    analysis_archive = out_dir / f"skillrm_rebuttal_analysis_{model_key}.tar.gz"
    with tempfile.TemporaryDirectory(prefix="skillrm-delivery-", dir=out_dir) as temporary:
        temporary_root = Path(temporary)
        summary_root = temporary_root / f"skillrm_rebuttal_summary_{model_key}"
        analysis_root = temporary_root / f"skillrm_rebuttal_analysis_{model_key}"
        copy_summary_files(summary_root, stats_root, runs, run_manifest)
        copy_analysis_files(analysis_root, stats_root, runs)
        create_archive(summary_root, summary_archive)
        create_archive(analysis_root, analysis_archive)
    checksums = {
        summary_archive.name: sha256(summary_archive),
        analysis_archive.name: sha256(analysis_archive),
    }
    (out_dir / "SHA256SUMS").write_text(
        "".join(f"{digest}  {filename}\n" for filename, digest in checksums.items()),
        encoding="utf-8",
    )
    delivery_manifest = {
        "status": "complete",
        "model_key": model_key,
        "run_count": len(run_manifest),
        "model_audit_count": audit_summary_count,
        "summary_archive": str(summary_archive),
        "analysis_archive": str(analysis_archive),
        "checksums": checksums,
        "local_checksum_file": str(out_dir / "SHA256SUMS"),
        "send_privately": [str(summary_archive), str(analysis_archive)],
    }
    (out_dir / "delivery_manifest.json").write_text(
        json.dumps(delivery_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return delivery_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and package minimal rebuttal outputs.")
    parser.add_argument("--main-root", required=True)
    parser.add_argument("--resource-subset-root", required=True)
    parser.add_argument("--stats-root")
    parser.add_argument("--out-dir")
    parser.add_argument("--model-key", default="qwen35_27b")
    parser.add_argument("--validate-runs-only", action="store_true")
    args = parser.parse_args()
    main_root = Path(args.main_root)
    subset_root = Path(args.resource_subset_root)
    if args.validate_runs_only:
        run_manifest = validate_runs(expected_runs(main_root, subset_root))
        print(json.dumps({"status": "complete", "run_count": len(run_manifest)}, indent=2))
        return
    if not args.stats_root or not args.out_dir:
        parser.error("--stats-root and --out-dir are required unless --validate-runs-only is set")
    delivery_manifest = package_results(
        main_root,
        subset_root,
        Path(args.stats_root),
        Path(args.out_dir),
        model_key=args.model_key,
    )
    print(json.dumps(delivery_manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
