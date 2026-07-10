#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if [[ $# -gt 1 ]]; then
  echo "usage: scripts/run_minimal_rebuttal_experiments.sh [qwen35_27b]" >&2
  exit 2
fi

model_key="${1:-qwen35_27b}"
if [[ "$model_key" != "qwen35_27b" ]]; then
  echo "The minimal rebuttal plan is fixed to qwen35_27b; got: ${model_key}" >&2
  exit 2
fi

: "${SKILLRM_BASE_URLS:?Set SKILLRM_BASE_URLS to the vLLM endpoints from the coauthor prompt.}"

export SKILLRM_BASE_URLS="$(python scripts/normalize_vllm_urls.py "$SKILLRM_BASE_URLS")"
export SKILLRM_MODEL="Qwen3.5-27B"
export SKILLRM_DATA_ROOT="${SKILLRM_DATA_ROOT:-${PWD}/data/rebuttal_openrs}"
export SKILLRM_REDACT_ENDPOINTS=1

main_root="${SKILLRM_MAIN_ROOT:-outputs/rebuttal_minimal/${model_key}/main}"
subset_root="${SKILLRM_RESOURCE_SUBSET_ROOT:-outputs/rebuttal_minimal/${model_key}/resource_subset_50}"
stats_root="${SKILLRM_REBUTTAL_STATS_ROOT:-outputs/rebuttal_minimal/${model_key}/stats}"
log_root="${SKILLRM_REBUTTAL_LOG_ROOT:-outputs/rebuttal_minimal/${model_key}/logs}"

mkdir -p "$log_root"
top_log="${log_root}/minimal_rebuttal_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$top_log") 2>&1

echo "model_key=${model_key}"
echo "main_root=${main_root}"
echo "subset_root=${subset_root}"
echo "stats_root=${stats_root}"
echo "base_url_count=$(python - <<'PY'
import os
print(len([item for item in os.environ["SKILLRM_BASE_URLS"].split(",") if item.strip()]))
PY
)"

python scripts/prepare_minimal_rebuttal_data.py --output "$SKILLRM_DATA_ROOT"
python scripts/check_data_paths.py --skip-jetts --skip-if-rewardbench
python scripts/check_endpoints.py --chat --tools --redact-urls
python scripts/audit_fair_resources.py --out-dir "$stats_root"

SKILLRM_RELEASE_SETTINGS="baseline skill_fair" \
  bash scripts/run_release_model.sh "$model_key" "$main_root"

bash scripts/run_resource_subset_ablation.sh "$model_key" "$subset_root"

python scripts/package_minimal_rebuttal_results.py \
  --main-root "$main_root" \
  --resource-subset-root "$subset_root" \
  --validate-runs-only

python scripts/summarize_rebuttal_stats.py \
  --main-root "$main_root" \
  --resource-subset-root "$subset_root" \
  --out-dir "$stats_root" \
  --bootstrap-samples 10000 \
  --audit-samples-per-bench 10

echo "inference_and_automatic_analysis_done"
echo "top_log=${top_log}"
echo "summary=${stats_root}/rebuttal_stats.md"
echo "model_audit_samples=${stats_root}/trace_audit_samples.jsonl"
echo "model_audit_instructions=${stats_root}/trace_model_audit_instructions.md"
