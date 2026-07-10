# Minimal Rebuttal Analysis

The rebuttal branch intentionally limits new inference to 12 Qwen3.5-27B jobs:
`baseline`, full `skill_fair`, and two complementary 50% fair-resource subsets
on RewardBench2, RM-Bench, and JudgeBench.

Company-side Codex should follow
`docs/codex_rebuttal_experiment_plan.md`. The complete workflow is:

```bash
export SKILLRM_BASE_URLS="ip1:port1,ip2:port2,..."
bash scripts/run_minimal_rebuttal_experiments.sh qwen35_27b
```

The launcher downloads pinned public data when `SKILLRM_DATA_ROOT` is unset,
checks chat/tool endpoints, runs the 12 jobs, and creates automatic statistics
and 30 blinded trace-audit inputs under:

```text
outputs/rebuttal_minimal/qwen35_27b
```

The active company-side Codex session must then audit those 30 rows without
opening `trace_audit_key.json`, validate the audit with
`scripts/summarize_trace_model_audit.py`, and run
`scripts/package_minimal_rebuttal_results.py`. The packaging command refuses to
complete without the validated model-audit files and the bounded qualitative
case note specified in the runbook.

## Resource Subsets

The ablation unit is a complete `resources.yaml` manifest entry, never lines
inside a resource file. With seed 0:

- Subset A keeps `rubric.generic_pairwise` and `bias_control`.
- Subset B keeps `principle.generic` and `aggregation.generic`.

Both keep `SKILL.md`, `output_format`, `final_answer`, and
`tool.python_sandbox`. Report both halves plus their mean/range; do not select
only the better half.

## Generated Evidence

- main and subset benchmark metrics;
- prompt/completion/total tokens across all nested LLM calls;
- wall-clock, latency, calls, skill triggers, resources, tools, and agent steps;
- baseline-to-Skill-RM improvements and regressions;
- paired cluster bootstrap intervals over fixed benchmark outputs;
- automatic trace provenance and runtime-verdict consistency checks;
- 30 outcome-blinded traces, validated Codex model-audit results, and an aggregate
  model-audit summary;
- a static audit showing that the standard-input fair package has no
  benchmark-specific, sample-reference, verifier, or external-pipeline entry.

The model audit is not a human evaluation, and the benchmark bootstrap is not
an IF-RL multi-seed result.

## Safety

Do not commit raw outputs, benchmark examples, model predictions, traces,
internal endpoints, logs, credentials, reviewer text, or rebuttal drafts. Send
the generated analysis archive only through an approved private channel.
