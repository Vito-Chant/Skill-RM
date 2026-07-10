#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


EXPECTED_STATIC_IDS = {
    "aggregation.generic",
    "bias_control",
    "output_format",
    "principle.generic",
    "rubric.generic_pairwise",
}
EXPECTED_RUNTIME_IDS = {"tool.python_sandbox"}
EXPECTED_PACKAGE_FILES = {
    "SKILL.md",
    "references/bias_control.md",
    "references/generic_aggregation.md",
    "references/generic_principles.md",
    "references/output_format.md",
    "resources.yaml",
    "rubrics/generic_pairwise.md",
}
FAIR_CONFIGS = (
    "configs/rewardbench2/skill_fair.yaml",
    "configs/rmbench/skill_fair.yaml",
    "configs/judgebench/skill_fair.yaml",
)
FORBIDDEN_KINDS = {"external_pipeline", "runtime_llm_pipeline", "runtime_sample", "runtime_verifier"}


def load_manifest(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected manifest object: {path}")
    return value


def audit(repo_root: Path) -> dict[str, Any]:
    from skillrm.runtime.resources import operational_sample_resources

    package_root = repo_root / "skills" / "reward_judge_fair"
    manifest_path = package_root / "resources.yaml"
    manifest = load_manifest(manifest_path)
    static = [item for item in manifest.get("resources", []) if isinstance(item, dict)]
    runtime = [item for item in manifest.get("runtime_resources", []) if isinstance(item, dict)]
    static_ids = {str(item.get("id")) for item in static}
    runtime_ids = {str(item.get("id")) for item in runtime}
    package_files = {
        path.relative_to(package_root).as_posix()
        for path in package_root.rglob("*")
        if path.is_file()
    }
    violations: list[str] = []
    if static_ids != EXPECTED_STATIC_IDS:
        violations.append(f"unexpected static ids: {sorted(static_ids ^ EXPECTED_STATIC_IDS)}")
    if runtime_ids != EXPECTED_RUNTIME_IDS:
        violations.append(f"unexpected runtime ids: {sorted(runtime_ids ^ EXPECTED_RUNTIME_IDS)}")
    if package_files != EXPECTED_PACKAGE_FILES:
        violations.append(f"unexpected package files: {sorted(package_files ^ EXPECTED_PACKAGE_FILES)}")
    for item in static + runtime:
        resource_id = str(item.get("id"))
        if str(item.get("leakage_level")) != "sample_visible":
            violations.append(f"{resource_id}: leakage_level is not sample_visible")
        allowed = {str(value) for value in (item.get("allowed_setting") or [])}
        if "skill_fair" not in allowed:
            violations.append(f"{resource_id}: not restricted to skill_fair")
        if str(item.get("implementation_kind")) in FORBIDDEN_KINDS:
            violations.append(f"{resource_id}: forbidden implementation kind {item.get('implementation_kind')}")
        if item.get("benchmarks"):
            violations.append(f"{resource_id}: benchmark-specific routing is present")

    runtime_probe: dict[str, Any] = {}
    poison_record = {
        "benchmark": "probe",
        "metadata": {"answer": "must-not-load"},
        "reference": "must-not-load",
        "ground_truth": "must-not-load",
        "verifier": "must-not-load",
    }
    for relative in FAIR_CONFIGS:
        config = load_manifest(repo_root / relative)
        if str(config.get("skill_allowed_setting")) != "skill_fair":
            violations.append(f"{relative}: skill_allowed_setting is not skill_fair")
        if str(config.get("skill_path")) != "skills/reward_judge_fair":
            violations.append(f"{relative}: unexpected skill_path")
        runtime_index, runtime_files = operational_sample_resources(poison_record, {}, config)
        probe_empty = not runtime_index and not runtime_files
        runtime_probe[relative] = {"sample_runtime_resources_empty": probe_empty}
        if not probe_empty:
            violations.append(f"{relative}: fair path exposed sample runtime resources")
    return {
        "status": "pass" if not violations else "fail",
        "manifest": str(manifest_path.relative_to(repo_root)),
        "static_resource_ids": sorted(static_ids),
        "runtime_resource_ids": sorted(runtime_ids),
        "package_files": sorted(package_files),
        "fair_config_runtime_probe": runtime_probe,
        "resource_count": len(static) + len(runtime),
        "all_resources_sample_visible": all(str(item.get("leakage_level")) == "sample_visible" for item in static + runtime),
        "benchmark_specific_resource_count": sum(1 for item in static + runtime if item.get("benchmarks")),
        "sample_reference_resource_count": sum(
            1
            for item in static + runtime
            if str(item.get("implementation_kind")) in {"runtime_sample", "runtime_verifier"}
        ),
        "external_pipeline_count": sum(
            1
            for item in static + runtime
            if str(item.get("implementation_kind")) in {"external_pipeline", "runtime_llm_pipeline"}
        ),
        "violations": violations,
    }


def markdown(report: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Standard-Input Fair Resource Audit",
            "",
            f"- status: {report['status']}",
            f"- manifest: `{report['manifest']}`",
            f"- total manifest resources: {report['resource_count']}",
            f"- benchmark-specific resources: {report['benchmark_specific_resource_count']}",
            f"- sample reference/verifier resources: {report['sample_reference_resource_count']}",
            f"- external pipelines: {report['external_pipeline_count']}",
            f"- all resources marked sample-visible: {report['all_resources_sample_visible']}",
            f"- fair configs exposing sample runtime resources: {sum(not item['sample_runtime_resources_empty'] for item in report['fair_config_runtime_probe'].values())}",
            "",
            "Static resources: " + ", ".join(f"`{item}`" for item in report["static_resource_ids"]),
            "",
            "Runtime resources: " + ", ".join(f"`{item}`" for item in report["runtime_resource_ids"]),
            "",
            "This audit concerns the standard-input `skill_fair` package only. It does not make a leakage-free claim for the separately reported resource-available setting.",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the standard-input fair skill resource boundary.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    report = audit(Path(args.repo_root).resolve())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fair_resource_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "fair_resource_audit.md").write_text(markdown(report), encoding="utf-8")
    if report["status"] != "pass":
        raise SystemExit("Fair resource audit failed: " + "; ".join(report["violations"]))
    print(f"Wrote {out_dir / 'fair_resource_audit.md'}")


if __name__ == "__main__":
    main()
