# MN5 verified-catalog validation, 2026-11-10

User authorized the debug queue and initial hard caps: Llama 1 GPU x 30 min,
GPT-OSS 4 GPUs x 45 min, Kimi 16 GPUs x 60 min (19.5 GPU-hours total maximum).
Newest existing image is vLLM 0.33.0 with Ray. No image rebuild.

`prepare.py` creates benchmark suites and additive trial overrides using the
experimental catalog. `submit-validation.py` calls the normal submit resolver,
stages its immutable request/config/batch script and unchanged `runner_core.py`,
then adds experiment-only `runtime.py` before calling `sbatch`. Shell previews
are saved as `*.sbatch`; `*.dry-run.json` preserves the resolved configurations.
These previews do not launch inference. `runtime.py` runs inside the allocation.

The official client measures fixed-budget synthetic throughput, with three
repeats and separate warmup. Additional checks save raw answer/tool responses
and near-limit C1 context capacity as `validation.json`. They are small serving
smoke checks, not a task-quality study. `answer_matches` for the long capacity
request is reported separately from capacity; repetitive filler is not a
retrieval benchmark. Kimi uses thinking off; GPT-OSS uses low effort.

Llama initially did not exist at the default checkpoint path; user downloaded
it during preparation. `llama-checkpoint.txt` preserves its config metadata.
No 1B substitution occurred.

Slurm accepted Llama job **48869045**. GPT-OSS and Kimi initial submissions
were rejected by `QOSMaxSubmitJobPerUserLimit` while Llama was pending. These
are scheduler rejections with zero compute time, not inference failures.
Run subsequent models sequentially in `acc_debug` as the submit slot frees.
No model has been promoted at this preparation stage.

The host SSH config has an ownership error in a system include; task calls use
`ssh -F /dev/null` with the explicit BSC user/host. No system config was edited.

## Reviewed progress

- Llama **48869045** completed (8m20s, 0.139 GPU-hours), 339 measured requests,
  correct simple answers and 16128-token context. Automatic tool roundtrip
  failed; not promoted. Basic-chat confirmation is prepared as `llama-chat.*`
  with a 15-minute cap, but has **not** been submitted.
- GPT-OSS **48870020** completed (13m10s on four GPUs, 0.878 GPU-hours), all 339
  measured requests and answer/tool/65280-prompt-token checks passed. Promoted
  exact inference arguments to the verified catalog; normal serving keeps the
  existing two-hour allocation convention. Benchmark cap remained 45 minutes.
- Kimi **48870833** was submitted by the original sequential controller after
  GPT-OSS ended. The interrupted stop command did not terminate the controller
  before submission. Controller has now exited, no extra trials are scheduled.
  Kimi is pending as of the saved accounting snapshot; no validation claimed.

Completed allocation use so far: **1.017 GPU-hours**. Full raw JSON and logs are
under the model subdirectories; each `verification.json` cross-checks the
original official results. Main model notes under `docs/` record the decisions.
User will notify when the queued job ends; do not leave an automatic waiter
or submission controller running. No new allocations from this result review.

## Kimi review and final confirmation

Kimi **48870833** completed all 339 measured requests and short answer/tool
checks, plus 119744-prompt-token C1 capacity. Its long-context exact-output
instruction failed (extra commentary), preserved as `answer_matches=false`.
Promoted its verified text-serving configuration with that limitation recorded
in `docs/kimi-k2.6-notes.md`. No EAGLE or multimodal support is claimed.

Llama chat-only confirmation **48872378** submitted on one GPU, 15-minute cap;
no automatic waiter/controller. Its shorter 128-output suite is only a profile
confirmation, not a matched speed comparison. Await user notification.

## Final result

Llama chat-only confirmation **48872378** completed in 2m13s on one GPU.
All 28 measured requests, 16 warmups, answer checks and 16128-token C1 capacity
passed. Four official JSON outputs were cross-checked. Promoted the basic-chat
profile; automatic tool calling remains disabled because the initial tool
roundtrip failed. All three requested models are now in the five-model normal
verified catalog. Model notes retain results, failure evidence and limitations.

Final campaign use: **8.107 GPU-hours**, or **8.143** including Kimi extern
cleanup. No further trial, automatic waiter or submission controller remains.
