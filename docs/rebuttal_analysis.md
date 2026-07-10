# Rebuttal Analysis Helpers

This branch contains lightweight helper scripts for the Skill-RM rebuttal.
It is intended to summarize existing experiment outputs without rerunning
model inference or uploading raw benchmark/model-output traces.

For company-side Codex execution, start from
`docs/codex_rebuttal_experiment_plan.md`. That document contains the handoff
prompt, one-command experiment launcher, recovery commands, and the list of
files to send back.

## What To Run

From the repository root, after existing main and ablation runs are available:

```bash
python scripts/summarize_rebuttal_stats.py \
  --main-root outputs/paper_main/qwen35_27b \
  --ablation-root outputs/ablations/qwen35_27b \
  --out-dir outputs/rebuttal_stats/qwen35_27b
```

Expected generated files:

```text
outputs/rebuttal_stats/qwen35_27b/rebuttal_stats.md
outputs/rebuttal_stats/qwen35_27b/rebuttal_stats.json
```

For the reviewer-requested resource sensitivity check, run the two
complementary 50% resource-subset ablations:

```bash
bash scripts/run_resource_subset_ablation.sh \
  qwen35_27b \
  outputs/resource_subset_50/qwen35_27b
```

Then include the subset root in the rebuttal summary:

```bash
python scripts/summarize_rebuttal_stats.py \
  --main-root outputs/paper_main/qwen35_27b \
  --ablation-root outputs/ablations/qwen35_27b \
  --resource-subset-root outputs/resource_subset_50/qwen35_27b \
  --out-dir outputs/rebuttal_stats/qwen35_27b
```

The run script first generates the two subset skill packages and configs:

```text
skills/reward_judge_fair_50pct_seed0_subset_a
skills/reward_judge_fair_50pct_seed0_subset_b
configs/rebuttal_resource_subset/*_skill_fair_50pct_seed0_subset_{a,b}.yaml
```

Subset A keeps `rubric.generic_pairwise` and `bias_control`. Subset B keeps
the complementary `principle.generic` and `aggregation.generic`. Both keep
`output_format` and `tool.python_sandbox` fixed so the ablation tests resource
guidance rather than JSON parseability or tool availability.

## Required Inputs

The script only reads existing output files:

```text
outputs/paper_main/qwen35_27b/*/*/metrics.json
outputs/paper_main/qwen35_27b/*/*/predictions.jsonl
outputs/ablations/qwen35_27b/*/*/metrics.json
outputs/ablations/qwen35_27b/*/*/predictions.jsonl
outputs/resource_subset_50/qwen35_27b/*/*/metrics.json
outputs/resource_subset_50/qwen35_27b/*/*/predictions.jsonl
```

If available, keep `traces.jsonl` locally for qualitative inspection, but do
not commit raw outputs to a public fork.

## What It Summarizes

- main benchmark metrics for baseline, `skill_fair`, and `skill_operational`;
- skill trigger rate;
- average viewed resources, tool calls, Python calls, agent steps, and latency;
- resource-family counts;
- baseline-wrong to Skill-RM-correct flips and reverse regressions.
- resource-subset accuracy, latency, trigger rate, resource views, and delta
  against the full `skill_fair` run.

## Safety

Do not commit:

- raw `outputs/` directories;
- benchmark examples or model outputs;
- internal endpoints, logs, or API keys;
- OpenReview reviewer text or rebuttal drafts.
