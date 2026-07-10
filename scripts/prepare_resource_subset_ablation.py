from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

import yaml


SOURCE_SKILL = Path("skills/reward_judge_fair")
CONFIG_SOURCES = {
    "rewardbench2": Path("configs/rewardbench2/skill_fair.yaml"),
    "rmbench": Path("configs/rmbench/skill_fair.yaml"),
    "judgebench": Path("configs/judgebench/skill_fair.yaml"),
}

ELIGIBLE_RESOURCE_IDS = [
    "aggregation.generic",
    "bias_control",
    "principle.generic",
    "rubric.generic_pairwise",
]
SEED = 0
SUBSET_A_RESOURCE_IDS = random.Random(SEED).sample(sorted(ELIGIBLE_RESOURCE_IDS), 2)
SUBSET_B_RESOURCE_IDS = [
    resource_id for resource_id in ELIGIBLE_RESOURCE_IDS if resource_id not in SUBSET_A_RESOURCE_IDS
]
SELECTION_ALGORITHM = (
    "subset_a=random.Random(seed).sample(sorted(eligible_resource_ids), 2); "
    "subset_b=complement over eligible_resource_ids"
)
FIXED_RESOURCE_IDS = ["output_format"]
FIXED_RUNTIME_RESOURCE_IDS = ["tool.python_sandbox"]
FIXED_COMPONENTS = ["SKILL.md", "output_format", "final_answer", "tool.python_sandbox"]

SUBSETS = {
    "subset_a": {
        "name": "seed0_sample",
        "description": "seed=0 2-of-4 sample over standard-input generic resources",
        "kept_resource_ids": SUBSET_A_RESOURCE_IDS,
    },
    "subset_b": {
        "name": "seed0_complement",
        "description": "complement of subset_a over standard-input generic resources",
        "kept_resource_ids": SUBSET_B_RESOURCE_IDS,
    },
}


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML object: {path}")
    return value


def write_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(value, handle, sort_keys=False, allow_unicode=True, width=1000)


def copy_file(src_root: Path, dst_root: Path, rel: str) -> None:
    src = src_root / rel
    dst = dst_root / rel
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def filter_manifest(
    manifest: dict[str, Any],
    kept_resource_ids: set[str],
    kept_runtime_ids: set[str],
) -> dict[str, Any]:
    resources = [
        item
        for item in manifest.get("resources", [])
        if isinstance(item, dict) and item.get("id") in kept_resource_ids
    ]
    runtime_resources = [
        item
        for item in manifest.get("runtime_resources", [])
        if isinstance(item, dict) and item.get("id") in kept_runtime_ids
    ]
    return {"resources": resources, "runtime_resources": runtime_resources}


def resource_paths(manifest: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for group in ("resources", "runtime_resources"):
        for item in manifest.get(group, []):
            if isinstance(item, dict) and isinstance(item.get("path"), str):
                paths.append(item["path"])
    return sorted(set(paths))


def prepare_subset_skill(repo_root: Path, subset_id: str, spec: dict[str, Any]) -> Path:
    src = repo_root / SOURCE_SKILL
    dst = repo_root / "skills" / f"reward_judge_fair_50pct_seed0_{subset_id}"
    manifest = load_yaml(src / "resources.yaml")
    kept_resource_ids = set(spec["kept_resource_ids"]) | set(FIXED_RESOURCE_IDS)
    filtered = filter_manifest(manifest, kept_resource_ids, set(FIXED_RUNTIME_RESOURCE_IDS))

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    copy_file(src, dst, "SKILL.md")
    write_yaml(dst / "resources.yaml", filtered)
    for rel in resource_paths(filtered):
        copy_file(src, dst, rel)

    metadata = {
        "subset_id": subset_id,
        "subset_name": spec["name"],
        "description": spec["description"],
        "seed": SEED,
        "selection_algorithm": SELECTION_ALGORITHM,
        "granularity": "resources.yaml manifest entry",
        "eligible_resource_ids": ELIGIBLE_RESOURCE_IDS,
        "kept_resource_ids": spec["kept_resource_ids"],
        "removed_resource_ids": [item for item in ELIGIBLE_RESOURCE_IDS if item not in spec["kept_resource_ids"]],
        "fixed_resource_ids": FIXED_RESOURCE_IDS,
        "fixed_runtime_resource_ids": FIXED_RUNTIME_RESOURCE_IDS,
        "fixed_components": FIXED_COMPONENTS,
    }
    (dst / "SUBSET_METADATA.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return dst


def prepare_subset_config(
    repo_root: Path,
    subset_id: str,
    spec: dict[str, Any],
    bench: str,
    model_key: str,
    run_root: Path,
) -> Path:
    config = load_yaml(repo_root / CONFIG_SOURCES[bench])
    config["skill_path"] = f"skills/reward_judge_fair_50pct_seed0_{subset_id}"
    config["output_dir"] = str((run_root / subset_id / bench).as_posix())
    config["setting_name"] = f"skill_fair_50pct_seed0_{subset_id}"
    config["resource_subset_ablation"] = {
        "enabled": True,
        "model_key": model_key,
        "subset_id": subset_id,
        "subset_name": spec["name"],
        "seed": SEED,
        "selection_algorithm": SELECTION_ALGORITHM,
        "granularity": "resources.yaml manifest entry",
        "eligible_resource_ids": ELIGIBLE_RESOURCE_IDS,
        "kept_resource_ids": spec["kept_resource_ids"],
        "removed_resource_ids": [item for item in ELIGIBLE_RESOURCE_IDS if item not in spec["kept_resource_ids"]],
        "fixed_resource_ids": FIXED_RESOURCE_IDS,
        "fixed_runtime_resource_ids": FIXED_RUNTIME_RESOURCE_IDS,
        "fixed_components": FIXED_COMPONENTS,
    }
    out = repo_root / "configs" / "rebuttal_resource_subset" / f"{bench}_skill_fair_50pct_seed0_{subset_id}.yaml"
    write_yaml(out, config)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare complementary 50% resource-subset ablations for rebuttal.")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--model-key", default="qwen35_27b")
    parser.add_argument("--run-root", default="outputs/resource_subset_50/qwen35_27b")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    run_root = Path(args.run_root)
    generated: list[str] = []
    for subset_id, spec in SUBSETS.items():
        generated.append(str(prepare_subset_skill(repo_root, subset_id, spec).relative_to(repo_root)))
        for bench in CONFIG_SOURCES:
            generated.append(str(prepare_subset_config(repo_root, subset_id, spec, bench, args.model_key, run_root).relative_to(repo_root)))
    print(json.dumps({"generated": generated, "subsets": SUBSETS}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
