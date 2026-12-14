# Model experiments

- For tracked work, use one GitHub issue per decision across all related jobs.
  Link the trial PR and model notes. Close with the decision and evidence,
  including failures. Keep raw results in the archive. This repo is public.
  Get approval before posting or spending compute.
- Before tuning, read the relevant model notes in `docs/`. For DeepSeek V4.1,
  start with `docs/deepseek-v4.1-notes.md`; detailed history is in
  `docs/experiment-history.md` and raw results are in `benchmarks/`.
- After experiments, update the model's Markdown notes with the change, job ID,
  results/failures, evidence paths, limitations and decision. Save useful JSON
  results/log excerpts under `benchmarks/`. Do not leave findings only in chat.
- Keep `vec_inf/config/marenostrum5/models.yaml` limited to verified serving
  configurations. Use trial overrides or `experimental-models.yaml` for tests.
  Update the main YAML only after validation, with evidence in the model notes.
- Compare matched checkpoints, workloads, token lengths, thinking/cache settings
  and concurrency. Separate measured facts from hypotheses and preserve failures.
- Run inference/benchmarks inside Slurm compute allocations, never login nodes.
  Respect the user's experiment budget.

- After archiving benchmark results or a new submission, run
  `python scripts/summarize_benchmarks.py` to refresh
  `docs/benchmark-results.md` and `benchmarks/index.json`. Preserve failures and
  workload/provenance fields; do not present unmatched trials as a ranking.
