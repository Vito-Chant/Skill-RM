from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest
import requests

from scripts.audit_fair_resources import audit
from scripts.normalize_vllm_urls import normalize_vllm_urls
from scripts.package_minimal_rebuttal_results import expected_runs, package_results, scrub, sha256, validate_runs
from scripts.prepare_resource_subset_ablation import SUBSETS
from scripts.summarize_rebuttal_stats import (
    audit_trace,
    build_report,
    markdown,
    paired_cluster_bootstrap,
    prepare_trace_audit_samples,
)
from scripts.summarize_trace_model_audit import summarize as summarize_model_audit
from scripts.summarize_trace_model_audit import validate as validate_model_audit
from skillrm.common import llm_client
from skillrm.common.io import metrics_for_stdout
from skillrm.runners import rewardbench2


ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def complete_metric(path: Path, accuracy: float = 1.0) -> dict:
    metric: dict = {"completed": 1, "wall_clock_sec": 1.0}
    if path.name == "rewardbench2":
        metric["official_leaderboard_average"] = accuracy
    elif path.name == "judgebench":
        metric["overall"] = {"acc_rate": accuracy}
    else:
        metric["overall"] = {"win_rate": accuracy}
    return metric


def complete_prediction(endpoint: str | None = None) -> dict:
    row = {
        "sample_id": "one",
        "request_error": None,
        "llm_call_count": 1,
        "usage_missing_call_count": 0,
        "prompt_tokens": 4,
        "completion_tokens": 1,
        "total_tokens": 5,
    }
    if endpoint is not None:
        row["endpoint"] = endpoint
    return row


def test_usage_collector_sums_nested_calls(monkeypatch) -> None:
    responses = iter(
        [
            {
                "content": "one",
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                "usage_present": True,
            },
            {
                "content": "two",
                "usage": {"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23},
                "usage_present": True,
            },
        ]
    )

    def fake_call(*args, **kwargs):
        return next(responses)

    monkeypatch.setattr(llm_client, "call_chat_completion", fake_call)
    with llm_client.collect_llm_usage() as usage:
        first = llm_client.call_with_retries("http://mock/v1", [], {"retries": 0})
        second = llm_client.call_with_retries("http://mock/v1", [], {"retries": 0})

    assert first["total_tokens"] == 12
    assert second["total_tokens"] == 23
    assert usage == {
        "llm_call_count": 2,
        "usage_missing_call_count": 0,
        "prompt_tokens": 30,
        "completion_tokens": 5,
        "total_tokens": 35,
    }


def test_successful_retry_clears_transient_error_and_counts_usage(monkeypatch) -> None:
    attempts = 0

    def fake_call(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise requests.Timeout("transient")
        return {
            "content": "ok",
            "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
            "usage_present": True,
        }

    monkeypatch.setattr(llm_client, "call_chat_completion", fake_call)
    monkeypatch.setattr(llm_client.time, "sleep", lambda _: None)
    with llm_client.collect_llm_usage() as usage:
        result = llm_client.call_with_retries("http://mock/v1", [], {"retries": 1})

    assert result["error"] is None
    assert result["total_tokens"] == 5
    assert usage["llm_call_count"] == 1


def test_rewardbench_ratings_preserve_partial_request_failure(monkeypatch) -> None:
    responses = iter(
        [
            {"content": "", "error": "timeout", "latency_sec": 1.0},
            {"content": "8", "error": None, "latency_sec": 1.0},
        ]
    )
    monkeypatch.setattr(rewardbench2, "call_with_retries", lambda *args, **kwargs: next(responses))
    row = rewardbench2.judge_official_ratings(
        {"id": "one", "prompt": "p", "chosen": ["a"], "rejected": ["b"]},
        "http://mock/v1",
        {},
        is_ties=False,
    )
    assert row["request_error"] == "timeout"


def test_normalize_vllm_urls_accepts_handoff_format() -> None:
    assert normalize_vllm_urls("10.0.0.1:8000，http://10.0.0.2:8001/v1/") == [
        "http://10.0.0.1:8000/v1",
        "http://10.0.0.2:8001/v1",
    ]


def test_seed_zero_resource_subsets_are_expected_complements() -> None:
    subset_a = set(SUBSETS["subset_a"]["kept_resource_ids"])
    subset_b = set(SUBSETS["subset_b"]["kept_resource_ids"])
    assert subset_a == {"rubric.generic_pairwise", "bias_control"}
    assert subset_b == {"principle.generic", "aggregation.generic"}
    assert not subset_a & subset_b


def test_metrics_stdout_redacts_endpoint_values(monkeypatch) -> None:
    monkeypatch.setenv("SKILLRM_REDACT_ENDPOINTS", "1")
    result = metrics_for_stdout({"accuracy": 1.0, "endpoints": ["http://private/v1"]})
    assert result == {"accuracy": 1.0, "endpoints": "<redacted:1>"}


def test_fair_resource_audit_passes() -> None:
    report = audit(ROOT)
    assert report["status"] == "pass"
    assert report["benchmark_specific_resource_count"] == 0
    assert report["sample_reference_resource_count"] == 0
    assert report["external_pipeline_count"] == 0
    assert all(item["sample_runtime_resources_empty"] for item in report["fair_config_runtime_probe"].values())


def test_paired_bootstrap_clusters_orders(tmp_path: Path) -> None:
    base = tmp_path / "base"
    skill = tmp_path / "skill"
    write_jsonl(
        base / "predictions.jsonl",
        [
            {"sample_id": "q1::order1", "original_sample_id": "q1", "correct": False},
            {"sample_id": "q1::order2", "original_sample_id": "q1", "correct": False},
            {"sample_id": "q2::order1", "original_sample_id": "q2", "correct": True},
        ],
    )
    write_jsonl(
        skill / "predictions.jsonl",
        [
            {"sample_id": "q1::order1", "original_sample_id": "q1", "correct": True},
            {"sample_id": "q1::order2", "original_sample_id": "q1", "correct": True},
            {"sample_id": "q2::order1", "original_sample_id": "q2", "correct": True},
        ],
    )
    result = paired_cluster_bootstrap(base, skill, "judgebench", samples=100, seed=0)
    assert result["paired_rows"] == 3
    assert result["clusters"] == 2
    assert result["row_level_delta"] == 2 / 3
    assert result["ci95_low"] is not None


def test_trace_audit_detects_phantom_claim() -> None:
    trace = {
        "steps": [
            {
                "tool_calls": [
                    {
                        "name": "view_resource",
                        "arguments": {"path": "rubrics/generic_pairwise.md"},
                    }
                ],
                "tool_results": [
                    {"ok": True, "tool": "view_resource", "path": "rubrics/generic_pairwise.md"}
                ],
            },
            {
                "tool_calls": [
                    {
                        "name": "final_answer",
                        "arguments": {"verdict": "A", "used_resources": ["missing.md"]},
                    }
                ],
                "tool_results": [],
            },
        ],
        "final": {"winner": "A", "resources_viewed": ["rubrics/generic_pairwise.md"]},
    }
    result = audit_trace(trace)
    assert result["missing_recorded_views"] == 0
    assert result["resource_claim_before_view_count"] == 1
    assert result["phantom_final_resource_claims"] == 1


def test_package_validation_requires_exactly_twelve_complete_runs(tmp_path: Path) -> None:
    main_root = tmp_path / "main"
    subset_root = tmp_path / "subsets"
    runs = expected_runs(main_root, subset_root)
    for _, path in runs:
        write_json(path / "dataset_summary.json", {"n": 1})
        write_json(path / "metrics.json", complete_metric(path))
        write_jsonl(path / "predictions.jsonl", [complete_prediction()])
        write_jsonl(path / "run_attempts.jsonl", [{"elapsed_sec": 1.0, "pending_at_start": 1}])
    manifest = validate_runs(runs)
    assert len(manifest) == 12
    assert scrub({"endpoint": "http://private/v1", "value": 1}) == {"endpoint": "<redacted>", "value": 1}


def test_model_audit_validation_and_summary(tmp_path: Path) -> None:
    samples = tmp_path / "samples.jsonl"
    results = tmp_path / "results.jsonl"
    write_jsonl(
        samples,
        [
            {"audit_id": "rewardbench2-01", "benchmark": "rewardbench2"},
            {"audit_id": "rmbench-01", "benchmark": "rmbench"},
        ],
    )
    write_jsonl(
        results,
        [
            {
                "audit_id": "rewardbench2-01",
                "resource_relevance": "relevant",
                "evidence_faithfulness": "faithful",
                "verdict_supported": "yes",
                "auditability": 5,
                "error_type": "none",
                "brief_reason": "The visible evidence supports the verdict.",
            },
            {
                "audit_id": "rmbench-01",
                "resource_relevance": "partly_relevant",
                "evidence_faithfulness": "partly_faithful",
                "verdict_supported": "partly",
                "auditability": 3,
                "error_type": "reasoning",
                "brief_reason": "One inference is weak.",
            },
        ],
    )
    rows, benchmarks = validate_model_audit(samples, results, expected_count=2)
    report = summarize_model_audit(rows, benchmarks)
    assert report["overall"]["n"] == 2
    assert report["overall"]["mean_auditability"] == 4


def test_rebuttal_report_and_thirty_trace_samples(tmp_path: Path) -> None:
    main_root = tmp_path / "main"
    subset_root = tmp_path / "subsets"
    stats_root = tmp_path / "stats"
    for bench in ("rewardbench2", "rmbench", "judgebench"):
        base_rows = []
        skill_rows = []
        traces = []
        for index in range(10):
            sample_id = f"{bench}-{index}"
            common = {
                "sample_id": sample_id,
                "original_sample_id": sample_id,
                "correct": index % 2 == 0,
                "latency_sec": 1.0,
                "llm_call_count": 1,
                "total_tokens": 10,
            }
            base_rows.append(common)
            skill_rows.append(
                {
                    **common,
                    "correct": index % 3 != 0,
                    "skill_available": True,
                    "skill_triggered": True,
                    "resource_view_count": 1,
                    "resources_viewed": ["rubrics/generic_pairwise.md"],
                    "agent_step_count": 2,
                    "tool_call_count": 2,
                    "python_sandbox_call_count": 0,
                }
            )
            traces.append(
                {
                    "sample_id": sample_id,
                    "initial_context": {
                        "visible_prompt": "prompt",
                        "candidate_responses": {"A": "a", "B": "b"},
                    },
                    "steps": [],
                    "final": {"winner": "A"},
                }
            )
        for method, rows in (("baseline", base_rows), ("skill_fair", skill_rows)):
            path = main_root / method / bench
            write_jsonl(path / "predictions.jsonl", rows)
            if method == "skill_fair":
                write_jsonl(path / "traces.jsonl", traces)
            if bench == "rewardbench2":
                metric = {"official_leaderboard_average": 0.6 if method == "baseline" else 0.7}
            elif bench == "judgebench":
                metric = {"overall": {"acc_rate": 0.6 if method == "baseline" else 0.7}}
            else:
                metric = {"overall": {"win_rate": 0.6 if method == "baseline" else 0.7}}
            write_json(path / "metrics.json", metric)
        for subset, accuracy in (("subset_a", 0.65), ("subset_b", 0.66)):
            path = subset_root / subset / bench
            write_jsonl(path / "predictions.jsonl", skill_rows)
            if bench == "rewardbench2":
                metric = {"official_leaderboard_average": accuracy}
            elif bench == "judgebench":
                metric = {"overall": {"acc_rate": accuracy}}
            else:
                metric = {"overall": {"win_rate": accuracy}}
            write_json(path / "metrics.json", metric)

    report = build_report(
        main_root,
        None,
        subset_root,
        bootstrap_samples=100,
        bootstrap_seed=0,
    )
    assert report["resource_subset_complement"]["rewardbench2"]["subset_mean"] == 0.655
    assert report["main_accuracy_delta"]["rewardbench2"] == pytest.approx(0.1)
    assert report["matched_cost_tradeoff"]["total"]["token_ratio"] == 1.0
    assert "Complementary 50% Fair Resource Subsets" in markdown(report)
    prepare_trace_audit_samples(main_root, stats_root, samples_per_bench=10, seed=0)
    assert len((stats_root / "trace_audit_samples.jsonl").read_text(encoding="utf-8").splitlines()) == 30
    input_sha256 = sha256(stats_root / "trace_audit_samples.jsonl")
    write_json(stats_root / "trace_model_audit_summary.json", {"input_samples_sha256": input_sha256})
    write_jsonl(stats_root / "trace_model_audit_results.jsonl", [{"audit_id": "placeholder"}])
    (stats_root / "trace_model_audit_summary.md").write_text("summary\n", encoding="utf-8")
    (stats_root / "qualitative_cases.md").write_text("cases\n", encoding="utf-8")
    prepare_trace_audit_samples(main_root, stats_root, samples_per_bench=10, seed=0)
    assert (stats_root / "trace_model_audit_results.jsonl").is_file()

    traces[0]["initial_context"]["visible_prompt"] = "changed prompt"
    write_jsonl(main_root / "skill_fair" / "judgebench" / "traces.jsonl", traces)
    prepare_trace_audit_samples(main_root, stats_root, samples_per_bench=10, seed=0)
    assert not (stats_root / "trace_model_audit_results.jsonl").exists()
    assert not (stats_root / "qualitative_cases.md").exists()


def test_package_creation_is_complete_and_redacted(tmp_path: Path) -> None:
    main_root = tmp_path / "private" / "main"
    subset_root = tmp_path / "private" / "subsets"
    stats_root = tmp_path / "private" / "stats"
    delivery_root = tmp_path / "delivery"
    private_endpoint = "http://10.2.3.4:8000/v1"
    for _, path in expected_runs(main_root, subset_root):
        write_json(path / "dataset_summary.json", {"n": 1})
        write_json(path / "metrics.json", {**complete_metric(path), "endpoints": [private_endpoint]})
        failed = complete_prediction(private_endpoint)
        failed["request_error"] = f"timeout at {private_endpoint}/chat/completions"
        write_jsonl(path / "predictions.jsonl", [failed, complete_prediction(private_endpoint)])
        write_jsonl(path / "run_attempts.jsonl", [{"elapsed_sec": 1.0, "pending_at_start": 1}])
    write_json(stats_root / "rebuttal_stats.json", {"main_root": str(main_root)})
    write_json(stats_root / "fair_resource_audit.json", {"status": "pass"})
    audit_ids = [f"audit-{index:02d}" for index in range(30)]
    write_jsonl(
        stats_root / "trace_audit_samples.jsonl",
        [{"audit_id": audit_id, "benchmark": "rewardbench2"} for audit_id in audit_ids],
    )
    write_json(stats_root / "trace_audit_key.json", {audit_id: {} for audit_id in audit_ids})
    write_json(
        stats_root / "trace_audit_input_manifest.json",
        {
            "sample_count": 30,
            "input_samples_sha256": sha256(stats_root / "trace_audit_samples.jsonl"),
            "audit_key_sha256": sha256(stats_root / "trace_audit_key.json"),
        },
    )
    write_jsonl(
        stats_root / "trace_model_audit_results.jsonl",
        [{"audit_id": audit_id} for audit_id in audit_ids],
    )
    write_json(
        stats_root / "trace_model_audit_summary.json",
        {
            "overall": {"n": 30},
            "input_samples_sha256": sha256(stats_root / "trace_audit_samples.jsonl"),
            "audit_results_sha256": sha256(stats_root / "trace_model_audit_results.jsonl"),
        },
    )
    for filename in (
        "rebuttal_stats.md",
        "fair_resource_audit.md",
        "trace_model_audit_summary.md",
        "trace_model_audit_instructions.md",
        "qualitative_cases.md",
    ):
        (stats_root / filename).parent.mkdir(parents=True, exist_ok=True)
        (stats_root / filename).write_text("summary\n", encoding="utf-8")
    manifest = package_results(
        main_root,
        subset_root,
        stats_root,
        delivery_root,
        model_key="qwen35_27b",
    )
    assert manifest["run_count"] == 12
    assert manifest["model_audit_count"] == 30

    with tarfile.open(manifest["analysis_archive"], "r:gz") as archive:
        prediction_member = next(item for item in archive.getmembers() if item.name.endswith("predictions.jsonl"))
        payload = archive.extractfile(prediction_member).read().decode("utf-8")
        assert private_endpoint not in payload
        assert "<redacted>" in payload
        assert len(payload.splitlines()) == 1
    with tarfile.open(manifest["summary_archive"], "r:gz") as archive:
        manifest_member = next(item for item in archive.getmembers() if item.name.endswith("run_manifest.json"))
        payload = archive.extractfile(manifest_member).read().decode("utf-8")
        assert str(tmp_path) not in payload
