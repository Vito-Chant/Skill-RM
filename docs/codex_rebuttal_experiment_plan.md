# Minimal Rebuttal Experiment Plan for Codex

This is an execution runbook for a fresh Codex session on the company compute
workspace. The human coauthor starts the Qwen3.5-27B vLLM servers and sends one
message containing this document URL and the server endpoints. Codex is
responsible for everything else: cloning, environment setup, data preparation,
execution, recovery, analysis, packaging, and the final handoff instructions.

## Human Message

The expected human message is intentionally short:

```text
According to https://github.com/Vito-Chant/Skill-RM/blob/rebuttal-analysis/docs/codex_rebuttal_experiment_plan.md,
run the rebuttal experiments. The Qwen3.5-27B vLLM server URLs are:
ip1:port1, ip1:port2, ...
```

The endpoints may be bare `ip:port` values. The launcher normalizes them to
OpenAI-compatible `/v1` base URLs. Do not ask the human for a data path unless
the pinned public OpenRS files cannot be downloaded.

## Scientific Context and Boundary

The paper's main standard-input comparison is Qwen3.5-27B direct judging versus
`skill_fair` on RewardBench2, RM-Bench, and JudgeBench. Reviewers requested a
small sensitivity check in which only 50% of the reusable guidance resources
are available, plus compute and orchestration statistics.

The paper already contains the relevant matched controls: `fair_flat_prompt`
flattens the complete skill document and fair resources into the prompt, while
`tool_only` exposes Python without skill resources. Do not rerun those controls.
Do not interpret the new analysis as isolating every component of Skill-RM.

Run exactly these 12 jobs:

1. `baseline` on RewardBench2, RM-Bench, and JudgeBench.
2. `skill_fair` on the same three benchmarks.
3. `subset_a` on the same three benchmarks.
4. `subset_b` on the same three benchmarks.

Do not run `skill_operational`, the original ablations, extra resource seeds,
extra backbones, Best-of-N, IF-RewardBench, or IF-RL. The IF-RL result in the
paper is a single training run; this workflow must not invent multi-seed or
confidence-interval claims for it.

The two seed-0 subsets are complementary over four optional guidance entries:

- Subset A: `rubric.generic_pairwise`, `bias_control`.
- Subset B: `principle.generic`, `aggregation.generic`.

`SKILL.md`, `output_format`, `final_answer`, and `python_sandbox` stay fixed so
the test measures missing reusable guidance rather than parser or runtime-tool
availability.

## Bootstrap From an Empty Workspace

Work in a persistent writable directory. If the repository is absent:

```bash
git clone --branch rebuttal-analysis --single-branch \
  https://github.com/Vito-Chant/Skill-RM.git
cd Skill-RM
```

If it already exists, verify the remote and update without rewriting local
outputs:

```bash
cd Skill-RM
git switch rebuttal-analysis
git pull --ff-only
```

Record `git rev-parse HEAD` in the final report. Create the environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Do not edit scientific configs, skills, prompts, benchmark data, seeds, or
metrics to accommodate a local failure. Operational fixes may be made only if
strictly necessary; report their diff and never push them without author
approval.

## Launch and Monitor

Set the endpoint string exactly as supplied by the human, then run:

```bash
export SKILLRM_BASE_URLS="ip1:port1,ip1:port2,..."
# Optional only when the server owner supplied a specific safe concurrency:
# export SKILLRM_WORKERS=80

bash scripts/run_minimal_rebuttal_experiments.sh qwen35_27b
```

The launcher automatically:

- normalizes endpoint URLs without printing them;
- downloads and validates four OpenRS files pinned to commit
  `4c7f22b570753630e91d8450205d33f1580a00df` when no data root is supplied;
- validates `/models`, chat completion, and required tool calling;
- audits the `skill_fair` manifest boundary;
- runs only the 12 required jobs with resume enabled;
- accumulates all multi-step and nested-call token usage and wall-clock time;
- computes paired cluster bootstrap intervals, orchestration statistics,
  baseline/Skill-RM flips, trace provenance checks, and 30 blinded trace samples;
- validates the 12 inference outputs and prepares the blinded model-audit input.

Keep the command running until completion. If the Codex terminal cannot remain
attached, run the same command in `tmux` and poll its log. Rerunning the exact
command resumes completed outputs. If an endpoint check fails, identify the
failed endpoint by its reported index, remove only that endpoint from the
environment value, and rerun.

Expected roots:

```text
outputs/rebuttal_minimal/qwen35_27b/main
outputs/rebuttal_minimal/qwen35_27b/resource_subset_50
outputs/rebuttal_minimal/qwen35_27b/stats
outputs/rebuttal_minimal/qwen35_27b/delivery
```

## Complete the Blinded Model Audit

The launcher intentionally stops before final packaging because the active
Codex 5.6 sol session must perform the requested model-based trace audit. This
does not use the Qwen vLLM endpoints and does not add an experiment job.

First read:

```text
outputs/rebuttal_minimal/qwen35_27b/stats/trace_model_audit_instructions.md
outputs/rebuttal_minimal/qwen35_27b/stats/trace_audit_samples.jsonl
```

Do **not** open `trace_audit_key.json` yet. Audit all 30 rows from only the
blinded fields and write exactly one JSON object per row to:

```text
outputs/rebuttal_minimal/qwen35_27b/stats/trace_model_audit_results.jsonl
```

The automatic analysis records an input SHA256. On a resumed run it preserves
an existing model audit only when the 30-row input is byte-identical; otherwise
stale model-audit and qualitative files are removed and must be regenerated.

Validate and summarize the frozen audit before unblinding it:

```bash
python scripts/summarize_trace_model_audit.py \
  --samples outputs/rebuttal_minimal/qwen35_27b/stats/trace_audit_samples.jsonl \
  --results outputs/rebuttal_minimal/qwen35_27b/stats/trace_model_audit_results.jsonl \
  --out-dir outputs/rebuttal_minimal/qwen35_27b/stats \
  --expected-count 30
```

Only after that command passes may Codex read `trace_audit_key.json` to identify
improved and regressed cases. Write
`outputs/rebuttal_minimal/qwen35_27b/stats/qualitative_cases.md` with at most one
improved and one regressed case per benchmark, chosen only from the 30 sampled
audit IDs. For each case, give the audit ID, the observed judging/resource-use
pattern, and the likely error or improvement mechanism. Do not reproduce full
prompts or candidate responses, and do not present this as formal annotation or
human evaluation. Then create the final redacted archives:

```bash
python scripts/package_minimal_rebuttal_results.py \
  --main-root outputs/rebuttal_minimal/qwen35_27b/main \
  --resource-subset-root outputs/rebuttal_minimal/qwen35_27b/resource_subset_50 \
  --stats-root outputs/rebuttal_minimal/qwen35_27b/stats \
  --out-dir outputs/rebuttal_minimal/qwen35_27b/delivery \
  --model-key qwen35_27b
```

## Completion Criteria

Do not report success merely because the shell command exited. Success requires:

- all 12 expected run directories;
- unique prediction counts matching every `dataset_summary.json`;
- no unresolved request errors;
- non-missing vLLM usage for every successful call, a primary benchmark metric,
  and accumulated wall-clock metadata for every run;
- `rebuttal_stats.md`, `rebuttal_stats.json`, and the fair-resource audit;
- exactly 30 validated rows in `trace_model_audit_results.jsonl` plus its
  JSON/Markdown summary;
- `qualitative_cases.md` with the bounded improved/regressed case analysis;
- both delivery archives and `SHA256SUMS`.

The trace audit hides gold labels, paired outcomes, and sampling categories,
but resource/tool use remains visible; it is therefore not method-blinded and
not a human evaluation. The paired bootstrap is over fixed benchmark outputs
and is not an IF-RL multi-seed result.

## Final Handoff

Read `outputs/rebuttal_minimal/qwen35_27b/delivery/delivery_manifest.json` and
tell the human to send only these two files privately to the paper author:

```text
skillrm_rebuttal_summary_qwen35_27b.tar.gz
skillrm_rebuttal_analysis_qwen35_27b.tar.gz
```

Keep `SHA256SUMS` locally and include both digest values in the final Codex
message so the paper author can verify the transfer without a third attachment.

Never commit or push raw outputs, predictions, traces, benchmark examples,
endpoint URLs, credentials, logs, or reviewer text. The analysis archive is
for an approved private transfer only.

Use this final response format:

```text
Status: completed / partially completed / blocked
Git commit:
Model: Qwen3.5-27B
Healthy endpoint count:
Completed jobs: N/12
Main metric table:
50% subset table including A/B mean and range:
Token and wall-clock summary:
Automatic trace-audit summary:
Outcome-blinded Codex model-audit summary:
Delivery files with sizes and SHA256:
Failures/retries or local operational changes:
Minimum human action, if blocked:
```

If blocked, include the exact failing command and a redacted error excerpt. Do
not include endpoint values or benchmark rows in the response.
