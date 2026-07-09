# Rebuttal Analysis Helpers

This branch contains lightweight helper scripts for the Skill-RM rebuttal.
It is intended to summarize existing experiment outputs without rerunning
model inference or uploading raw benchmark/model-output traces.

## What To Run

From the repository root, after existing runs are available:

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

## Required Inputs

The script only reads existing output files:

```text
outputs/paper_main/qwen35_27b/*/*/metrics.json
outputs/paper_main/qwen35_27b/*/*/predictions.jsonl
outputs/ablations/qwen35_27b/*/*/metrics.json
outputs/ablations/qwen35_27b/*/*/predictions.jsonl
```

If available, keep `traces.jsonl` locally for qualitative inspection, but do
not commit raw outputs to a public fork.

## What It Summarizes

- main benchmark metrics for baseline, `skill_fair`, and `skill_operational`;
- skill trigger rate;
- average viewed resources, tool calls, Python calls, agent steps, and latency;
- resource-family counts;
- baseline-wrong to Skill-RM-correct flips and reverse regressions.

## Safety

Do not commit:

- raw `outputs/` directories;
- benchmark examples or model outputs;
- internal endpoints, logs, or API keys;
- OpenReview reviewer text or rebuttal drafts.

