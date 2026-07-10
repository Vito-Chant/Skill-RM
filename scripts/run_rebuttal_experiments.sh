#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
  echo "usage: scripts/run_rebuttal_experiments.sh [qwen35_9b|qwen35_27b|qwen35_35b_a3b|qwen35_122b_a10b]" >&2
  exit 2
fi

model_key="${1:-qwen35_27b}"

: "${SKILLRM_DATA_ROOT:?Set SKILLRM_DATA_ROOT to the OpenRS-compatible benchmark data directory.}"
: "${SKILLRM_BASE_URLS:?Set SKILLRM_BASE_URLS to comma-separated OpenAI-compatible /v1 endpoints.}"

run_main="${RUN_MAIN:-1}"
run_ablations="${RUN_ABLATIONS:-1}"
run_resource_subset="${RUN_RESOURCE_SUBSET:-1}"
run_summary="${RUN_SUMMARY:-1}"
check_setup="${CHECK_SETUP:-1}"

main_root="${SKILLRM_MAIN_ROOT:-outputs/paper_main/${model_key}}"
ablation_root="${SKILLRM_ABLATION_ROOT:-outputs/ablations/${model_key}}"
resource_subset_root="${SKILLRM_RESOURCE_SUBSET_ROOT:-outputs/resource_subset_50/${model_key}}"
stats_root="${SKILLRM_REBUTTAL_STATS_ROOT:-outputs/rebuttal_stats/${model_key}}"
log_root="${SKILLRM_REBUTTAL_LOG_ROOT:-outputs/rebuttal_logs/${model_key}}"

mkdir -p "$log_root"
top_log="${log_root}/rebuttal_experiments_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$top_log") 2>&1

echo "model_key=${model_key}"
echo "main_root=${main_root}"
echo "ablation_root=${ablation_root}"
echo "resource_subset_root=${resource_subset_root}"
echo "stats_root=${stats_root}"
echo "run_main=${run_main}"
echo "run_ablations=${run_ablations}"
echo "run_resource_subset=${run_resource_subset}"
echo "run_summary=${run_summary}"
echo "check_setup=${check_setup}"
echo "base_url_count=$(python - <<'PY'
import os
print(len([x for x in os.environ["SKILLRM_BASE_URLS"].split(",") if x.strip()]))
PY
)"

if [[ "$check_setup" == "1" ]]; then
  python scripts/check_data_paths.py --skip-jetts --skip-if-rewardbench
  python scripts/check_endpoints.py --chat
fi

if [[ "$run_main" == "1" ]]; then
  bash scripts/run_release_model.sh "$model_key" "$main_root"
elif [[ ! -d "$main_root" ]]; then
  echo "warning: RUN_MAIN=0 but main_root does not exist: ${main_root}" >&2
fi

if [[ "$run_ablations" == "1" ]]; then
  bash scripts/run_ablation_model.sh "$model_key" "$ablation_root"
elif [[ ! -d "$ablation_root" ]]; then
  echo "warning: RUN_ABLATIONS=0 but ablation_root does not exist: ${ablation_root}" >&2
fi

if [[ "$run_resource_subset" == "1" ]]; then
  bash scripts/run_resource_subset_ablation.sh "$model_key" "$resource_subset_root"
elif [[ ! -d "$resource_subset_root" ]]; then
  echo "warning: RUN_RESOURCE_SUBSET=0 but resource_subset_root does not exist: ${resource_subset_root}" >&2
fi

if [[ "$run_summary" == "1" ]]; then
  summary_args=(--main-root "$main_root" --out-dir "$stats_root")
  if [[ -d "$ablation_root" ]]; then
    summary_args+=(--ablation-root "$ablation_root")
  fi
  if [[ -d "$resource_subset_root" ]]; then
    summary_args+=(--resource-subset-root "$resource_subset_root")
  fi
  python scripts/summarize_rebuttal_stats.py "${summary_args[@]}"
fi

echo "done"
echo "top_log=${top_log}"
echo "stats_md=${stats_root}/rebuttal_stats.md"
echo "stats_json=${stats_root}/rebuttal_stats.json"

