# Saved benchmark evidence

Open [the consolidated results table](../docs/benchmark-results.md) for all
locally retained structured trials, including failures and known submissions.
[index.json](index.json) contains the same normalized data with full provenance
and metric ranges for further analysis.

Raw results remain in the model/date/run directories. Archive JSON results,
resolved configurations, provenance and useful logs after each experiment.
Compressed raw profiler traces (`*.trace.json.gz`) stay in local or external
storage. Profile analysis files may list those trace names for provenance;
the traces themselves are not included in Git.

Then refresh both indexes without network access or GPU work:

```bash
python scripts/summarize_benchmarks.py
```

A submission without archived results is listed as such, not treated as a live
scheduler status. Jobs recorded only in prose or external scratch need their
structured results archived first. The table preserves distinct protocols;
it does not rank unmatched models/workloads.
