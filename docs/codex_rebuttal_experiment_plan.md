# Rebuttal Experiment Plan for Codex

This document is meant to be read by Codex on the company compute machine.
The human coauthor should only provide the repository checkout, data path, and
OpenAI-compatible model endpoints. Codex should then run, monitor, summarize,
and report the rebuttal experiments.

## Human Handoff Prompt

Paste this to Codex from the repository root:

```text
You are in the Skill-RM repository root on the company compute machine.
Read docs/codex_rebuttal_experiment_plan.md and execute it.

Experiment environment:
- MODEL_KEY: qwen35_27b
- SKILLRM_DATA_ROOT: <absolute path to OpenRS-compatible data root>
- SKILLRM_BASE_URLS: <comma-separated OpenAI-compatible /v1 endpoint URLs>
- SKILLRM_WORKERS: <optional worker count; leave unset unless needed>

Please validate data paths and endpoints, run the rebuttal experiments,
resume automatically if partial outputs already exist, generate the rebuttal
summary, and tell me exactly which result files to send back. Do not commit or
push raw outputs, logs, endpoints, API keys, benchmark examples, or model
predictions.
```

## Human Setup

The human coauthor should do only these steps:

1. Clone or update the fork branch:

```bash
git clone -b rebuttal-analysis https://github.com/Vito-Chant/Skill-RM.git
cd Skill-RM
```

2. Install the project environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

3. Start enough OpenAI-compatible judge-model servers, for example vLLM, and
   provide Codex with:

```text
MODEL_KEY=qwen35_27b
SKILLRM_DATA_ROOT=/abs/path/to/openrs_data
SKILLRM_BASE_URLS=http://host1:8000/v1,http://host2:8000/v1
```

Do not paste private API keys or internal credentials into GitHub issues,
commits, or public logs.

## Required Experiment Scope

Assume prior outputs are unavailable. Run the following in order:

1. Main reward-judging matrix:
   `baseline`, `skill_fair`, and `skill_operational` on RewardBench2,
   JudgeBench, and RM-Bench.
2. Resource-use ablations:
   `fair_flat_prompt`, `flat_prompt`, and `tool_only` on the same three
   benchmarks.
3. Reviewer-requested resource sensitivity check:
   two complementary 50% resource-subset ablations for `skill_fair`.
4. Rebuttal summary tables and JSON.

Do not run IF-RL, additional model sizes, or multi-seed experiments unless the
human explicitly asks. Those are lower priority for the rebuttal.

## One-Command Execution

Codex should set the environment and run:

```bash
export SKILLRM_DATA_ROOT="/abs/path/to/openrs_data"
export SKILLRM_BASE_URLS="http://host1:8000/v1,http://host2:8000/v1"
# Optional:
# export SKILLRM_WORKERS=80

bash scripts/run_rebuttal_experiments.sh qwen35_27b
```

The script validates data and endpoints, runs all required experiments, and
writes:

```text
outputs/paper_main/qwen35_27b
outputs/ablations/qwen35_27b
outputs/resource_subset_50/qwen35_27b
outputs/rebuttal_stats/qwen35_27b
outputs/rebuttal_logs/qwen35_27b
```

All underlying runners use resume-friendly configs. If a job is interrupted,
rerun the same command.

## Partial Execution

If the human says main outputs already exist and only the reviewer-requested
resource subset is needed:

```bash
RUN_MAIN=0 RUN_ABLATIONS=0 RUN_RESOURCE_SUBSET=1 \
bash scripts/run_rebuttal_experiments.sh qwen35_27b
```

If time is tight and original ablation outputs are not needed:

```bash
RUN_ABLATIONS=0 bash scripts/run_rebuttal_experiments.sh qwen35_27b
```

If Codex only needs to regenerate tables from existing outputs:

```bash
RUN_MAIN=0 RUN_ABLATIONS=0 RUN_RESOURCE_SUBSET=0 RUN_SUMMARY=1 \
bash scripts/run_rebuttal_experiments.sh qwen35_27b
```

## Manual Recovery Commands

Use these only if the one-command script fails and the failure is localized.

```bash
bash scripts/run_release_model.sh \
  qwen35_27b \
  outputs/paper_main/qwen35_27b

bash scripts/run_ablation_model.sh \
  qwen35_27b \
  outputs/ablations/qwen35_27b

bash scripts/run_resource_subset_ablation.sh \
  qwen35_27b \
  outputs/resource_subset_50/qwen35_27b

python scripts/summarize_rebuttal_stats.py \
  --main-root outputs/paper_main/qwen35_27b \
  --ablation-root outputs/ablations/qwen35_27b \
  --resource-subset-root outputs/resource_subset_50/qwen35_27b \
  --out-dir outputs/rebuttal_stats/qwen35_27b
```

## What To Report Back

At the end, Codex should tell the human to send these files privately:

```text
outputs/rebuttal_stats/qwen35_27b/rebuttal_stats.md
outputs/rebuttal_stats/qwen35_27b/rebuttal_stats.json
outputs/paper_main/qwen35_27b/summary_official_acc.md
```

Also report:

```text
outputs/resource_subset_50/qwen35_27b/subset_a/*/metrics.json
outputs/resource_subset_50/qwen35_27b/subset_b/*/metrics.json
```

Do not commit raw `outputs/`, `predictions.jsonl`, `traces.jsonl`, endpoint
URLs, API keys, or internal logs. If the author needs detailed error analysis,
send raw prediction/trace files only through an approved private channel.

## Final Codex Response Format

When finished, Codex should report:

```text
Status: completed / partially completed / blocked
Model key:
Endpoint count:
Commands run:
Completed output roots:
Summary files:
Main metric table:
50% subset metric table:
Failures or retries:
Files the human should send back:
```

If blocked, include the exact failing command, the last 50 log lines, and the
minimum human action needed.

