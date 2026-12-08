# Performance tuning — 2026-11-10

Objective corrected by the user: optimize single-user latency **and** throughput
around 16 concurrent requests. The earlier catalog campaign measured serving
baselines; it did not establish performance-optimal configurations.

First comparison: Kimi TP16/Marlin, identical image/checkpoint/context/cache,
reasoning off, batching and parsers; EAGLE3 off versus three speculative tokens.
Both profiles mount the same read-only draft path and validated benchmark-only
pandas dependency bundle. Only the EAGLE profile loads the draft. No main catalog
change until results justify it.

Official vLLM client, two screening repeats, C1 and C16, separate warmup. Fixed
traffic: 1024 requested input / 512 output, 8/16 requests. Representative text:
handwritten coding/extraction/reasoning prompts reused from the earlier DeepSeek
suite, 8/16 requests, natural EOS with a 512-token cap. These are not captured
production conversations. Same dataset hash, seeds and settings across profiles.
96 measured requests per profile. Random-token speculation acceptance is not a
substitute for the task-prompt result. No cross-model ranking.

Report paired C1 TTFT/TPOT/end-to-end latency and C16 output throughput, actual
input/output lengths, errors, per-run variation, draft acceptance and GPU use.
Compare response/token lengths before claiming a speedup. Preserve generated
answers and check the performance winner's answer/tool/context behavior. A
winner at only one concurrency is a tradeoff, not a universal replacement.
Two repeats are a screening result, not tail-latency/SLO certification.

Prefix caching remains enabled, with no cache reset between cases/repeats.
Each profile starts a fresh server; workloads and order match. Filesystem/JIT
caches can be warmer in the later allocation, so report startup separately from
steady-state performance and do not attribute startup differences to EAGLE.

Debug queue runs one allocation at a time. Control hard cap 17 minutes, EAGLE
18 minutes, each on 16 GPUs. Combined maximum 9.333 GPU-hours; with the prior
8.143 GPU-hours, the upper bound is 17.476, below the original 19.5-hour cap.
A failure or budget exhaustion stops the comparison; do not extend automatically.
No automatic waiter/submission controller. User reports when each job ends.

Next hypotheses, conditional on results and remaining budget: GPT-OSS TP2
versus TP4 (same context/KV/workload), and Llama 2048/4096/16384 prefill token
budgets. These may affect C1 and C16 differently; none is a measured improvement.
GPT-OSS TP1 is not assumed to fit a 64GB H100.

Sources: https://docs.vllm.ai/en/v0.33.0/features/speculative_decoding/ and
https://docs.vllm.ai/en/v0.33.0/configuration/optimization/ . Draft metadata is
inspected from the existing MN5 checkpoint; runtime compatibility remains to
be validated on compute nodes.

Control submitted as **48872792**; EAGLE remains staged, not submitted. No automatic waiter/controller.

Control **48872792** passed all 96 measured requests (14m58s). EAGLE3 candidate **48873277** submitted with the identical suite; pending. No catalog tuning change or automatic waiter.

EAGLE3 **48873277** completed all 96 measured requests. Fixed-budget throughput
improved 65.4% at C1 and 30.6% at C16, with slightly worse TTFT. Task-prompt
throughput improved 98.2%/79.6% with changed response lengths/texts. Full details
and limitations: `kimi-comparison.json` and `docs/kimi-k2.6-notes.md`. Promoted
EAGLE3 for the measured C1/C16 decode/throughput target. Conservative total use
16.0625 GPU-hours; 3.4375 remain. No global-optimum or output-equivalence claim.

GPT-OSS TP4 control **48873923** submitted (4 GPUs, 15-minute cap); TP2 remains staged. Same C1/C16 fixed/task protocol, low effort. No automatic controller.

GPT-OSS TP4 control **48873923** passed all 96 measured requests. TP2 candidate **48875958** submitted on two GPUs with a 15-minute cap; matched suite. Results pending, no controller.

GPT-OSS TP2 **48875958** passed all 96 measured requests but lost speed to TP4:
fixed throughput -15.2% C1 / -30.8% C16, despite improved throughput per GPU.
Retain TP4 for the requested speed targets. Details: `gpt-oss-comparison.json`.
Llama 4096/16384/2048 batch candidates are prepared with an identical C1/C16
suite, 8-minute caps on one GPU each; no inferred winner or controller.
