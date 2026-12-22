# Benchmark models and serving profiles

The consolidated [benchmark results ledger](benchmark-results.md) lists retained
trials, failures, workload settings, per-case performance and evidence links.
Refresh it locally with `python scripts/summarize_benchmarks.py` after saving
new results under `benchmarks/`. Jobs whose results have not been fetched are
marked explicitly; the report does not query Slurm.

`vec-inf-mn5 bench` runs the installed **official `vllm bench serve`** client
inside the same Slurm allocation as its server. It resolves the existing model
catalog, starts Ray for multinode profiles, waits for `/health`, runs a fixed
suite, saves results, and exits. There is no tunnel and no inference on login
nodes. The client shares the head container/step, avoiding a second Slurm
step's resource reservation.

## Run a suite

```bash
# Resolve the profile and inspect its batch script; submit no allocation.
uv run vec-inf-mn5 --json bench run DeepSeek-V4.1-Flash-1017 \
  --suite examples/benchmarks/deepseek.yaml --dry-run

# Submit one benchmark and wait for completion.
uv run vec-inf-mn5 bench run DeepSeek-V4.1-Flash-1017 \
  --suite examples/benchmarks/deepseek.yaml --wait

# Or submit asynchronously, then inspect it.
uv run vec-inf-mn5 --json bench run DeepSeek-V4.1-Flash-1017 \
  --suite examples/benchmarks/deepseek.yaml
uv run vec-inf-mn5 --json bench status JOB_ID
uv run vec-inf-mn5 --json bench results JOB_ID > results.json
uv run vec-inf-mn5 bench list
uv run vec-inf-mn5 bench cancel JOB_ID
```

The existing source synchronization runs when needed, including before a dry
run. A dry run means **no Slurm submission**, rather than no remote filesystem
access. Interrupting `--wait` or exceeding `--wait-timeout` leaves the submitted
job running; use `bench cancel` to stop it explicitly.

Initial support covers vLLM chat-generating LLM/VLM profiles: single-node
containers or virtual environments, and multinode Ray containers. SGLang,
embedding/audio backends, and multinode virtual environments are rejected.
The client runs from each profile's own environment; it does not install or
upgrade vLLM. Images must provide `vllm bench serve` and its dependencies.
Version-specific unsupported options fail visibly instead of being dropped.
The installed client's help is checked before loading model weights.
Custom datasets also require an importable `pandas` installation (part of
`vllm[bench]`); the runner checks it before starting the server. CLI help and
random benchmarks can work even when this optional dependency is missing.

## Recommended suites for the current models

Keep the reasoning controls explicit; the runner does not guess them from the
model name. Start with these files, then change one workload dimension at a time:

| Suite in `examples/benchmarks/` | Model | Server chat-template kwargs | Long-generation output | Ready / case / whole-run limits |
| --- | --- | --- | ---: | --- |
| `deepseek.yaml` | DeepSeek V4.1, including 1017 | `thinking: false` | 8192 | 3600 / 900 / 5400 seconds |
| `nemotron.yaml` | Nemotron-3 Super FP8 | `enable_thinking: false` | 2048 | 1200 / 300 / 1800 seconds |
| `glm.yaml` | GLM-5.3-Flash | `reasoning_effort: low`, `clear_thinking: true` | 2048 | 1800 / 600 / 2700 seconds |

All three use 1024 requested input tokens, 512 output tokens for C1/C4/C16,
16/32/64 requests per repeat respectively, three repeats, temperature zero,
fixed lengths, no shared random prefix, and four client threads. A separate
16-request/128-output warmup is excluded from measurements. The long-generation
case is one request per repeat. These are practical performance comparisons,
not statistically strong p99/SLO studies: increase request counts for tail latency.
DeepSeek's 8192-output case is deliberately retained for long decode testing;
match its length to the others before comparing that case across models.

`--request-rate: inf` saturates the configured client concurrency; it is not a
production arrival-rate simulation. Use a positive finite rate for that separate
experiment. Client concurrency can exceed server `--max-num-seqs` to measure
queueing, but cannot exceed the number of requests in the case.

```bash
uv run vec-inf-mn5 bench run NVIDIA-Nemotron-3-Super-120B-A12B-FP8 \
  --experimental --suite examples/benchmarks/nemotron.yaml --wait
uv run vec-inf-mn5 bench run GLM-5.3-Flash \
  --experimental --suite examples/benchmarks/glm.yaml --wait
```

Nemotron and GLM defaults reproduce the workload settings of completed jobs
48147065 and 48155574; the new suite names have their own fingerprints. This
change did not submit another allocation or change any serving profile.
The generic `random.yaml` intentionally leaves reasoning at model defaults;
use the model-specific files for comparisons. `custom.yaml` is a template:
replace its remote dataset path and add the appropriate server reasoning kwargs.

GLM's low effort is **not thinking off**. `clear_thinking` strips earlier
assistant reasoning from conversation history; it does not disable new reasoning
and has no effect on these single-user-message synthetic prompts. DeepSeek's
v0.31 tokenizer accepts both `thinking` and `enable_thinking`; conflicting
values are rejected here rather than relying on its Boolean-OR precedence.

## Workloads

A suite is a YAML/JSON file with shared official CLI arguments and named cases:

```yaml
version: 1
name: fixed-text
repeats: 3
seed: 42
ready_timeout_seconds: 3600
case_timeout_seconds: 900
run_timeout_seconds: 5400
client_threads: 4
reset_prefix_cache: false
args:
  --dataset-name: random
  --random-input-len: 1024
  --random-output-len: 512
  --random-range-ratio: 0
  --random-prefix-len: 0
  --temperature: 0
  --ignore-eos: true
  --request-rate: inf
cases:
  - name: c1
    args: {--num-prompts: 16, --max-concurrency: 1}
  - name: c16
    args: {--num-prompts: 64, --max-concurrency: 16}
```

Each case must specify positive `--num-prompts` and `--max-concurrency`, either
in shared arguments or in the case. Dict/list values become JSON CLI values;
`true` adds a Boolean flag and `false` omits it. Managed routing, output,
authentication, readiness, warmup and seed options cannot be overridden.
The first implementation uses the `openai-chat` backend.

Random workloads must specify positive input and output lengths explicitly
(dataset-specific flags or `--input-len`/`--output-len`). General length flags
take precedence over dataset-specific flags, matching upstream vLLM. Range
ratios must be in `[0, 1)`; `{input: 0.5, output: 0}` varies inputs while retaining
a fixed output budget. Quoted Boolean strings such as `"false"` are rejected.

The runner protects the chat endpoint and prevents `--extra-body` from overriding
model/messages, output budgets, streaming/usage collection, EOS handling or
completion counts. Sampling controls cannot be supplied twice via CLI and body.
Use `--extra-body.chat_template_kwargs` for server-side reasoning controls;
`--chat-template-kwargs` alone only controls client-side dataset formatting.
Case/warmup arguments replace shared arguments by flag, not recursively. A
case-specific `--extra-body` replaces the whole body; repeat the reasoning kwargs
there if changing another body field.

Repeats use deterministic, distinct seeds, identical across candidate profiles.
An optional `warmup` case runs once with a different seed and is excluded from
aggregates. The runner disables the CLI's internal inference readiness check
and repeated-first-prompt warmup, which could otherwise prime a measured
prompt's prefix cache. It detects server exit while waiting and benchmarking.

Synthetic random tokens are useful for controlled lengths, but their DSpark
acceptance can differ substantially from application traffic. For realistic
coding/chat/agent workloads, use `examples/benchmarks/custom.yaml` with your
own JSONL dataset (`{"prompt": "..."}` per line). Dataset paths refer to
**remote files visible inside the container**, normally under the configured
work directory. Upload datasets first; this command does not upload local
files or download data on compute nodes. Dataset file hashes are recorded.

The custom suite requires `--skip-chat-template: true`: the OpenAI chat server
must format raw prompts exactly once, not receive a client-formatted conversation
inside a user message. The runtime checks that the custom file exists inside
the allocation before starting the model. `--custom-output-len: -1` is supported
when each JSONL row supplies `output_tokens`.

For custom traffic, leave `--ignore-eos` absent for natural stopping and report
actual output lengths. Add `--ignore-eos: true` for a fixed-token performance
test; the runtime then checks every output length. vLLM 0.31/0.32 **forces**
`ignore_eos` for the random dataset even when the flag is omitted, so
`--ignore-eos: false` is rejected there. `--no-stream` is allowed: it disables
streaming **dataset loading**, not streamed HTTP responses.

Synthetic fixed budgets can continue generating past a natural answer. They
measure throughput, not semantic quality or tool correctness, and random-token
speculation acceptance is not representative of agent traffic.

Prefix caching remains enabled or disabled as specified by the serving
profile. `reset_prefix_cache: false` preserves its state, including reuse
between custom-dataset repeats. `true` requires a working
`POST /reset_prefix_cache`; an unsupported endpoint fails the protocol rather
than silently changing it. For the v0.31 Rust frontend, use `false` and account
for this when choosing custom prompts/repeats.

## Try configurations without editing the catalog

```bash
uv run vec-inf-mn5 --json bench run DeepSeek-V4.1-Flash-1017 \
  --suite examples/benchmarks/deepseek.yaml \
  --overrides examples/benchmarks/trial-overrides.yaml --wait
```

Overrides merge `env` and `vllm_args` into the selected profile. Other supported
keys replace their profile values: `image_path`, `bind`, `num_nodes`,
`gpus_per_node`, `cpus_per_task`, `time`, `qos`, and `partition`.
Site resource policies and allocation validation still apply. Checkpoint/model
changes require selecting another catalog profile.

Within `env`/`vllm_args`, `null` removes an inherited key. A structured JSON
serving argument such as `--speculative-config` may be a complete YAML mapping.
It replaces that argument's entire value; it is not recursively merged.
In `vllm_args`, `true` emits the bare serving flag and `false` omits it.
Use `false` to suppress an inherited flag and rely on the engine default.
Set a supported explicit `--no-*` flag to `true` to pass it to vLLM.

## Results and agent-driven experiments

Each trial gets a unique directory under `WORK_DIR/benchmarks/`. Before
submission, it saves the resolved serving config, normalized suite and
fingerprint, batch script, and a standalone copy of the runner. Queued trials
therefore retain their own orchestration inputs. External image, dataset and
patch paths must remain available; runtime versions, dataset hashes and
mounted Python patch hashes identify what actually ran.

The results include:

- Original detailed vLLM JSON, command argv and console log for every invocation.
- Warmup/measured distinction, deterministic seeds and per-case failure status.
- Per-run request/token counts and latency/throughput metrics, including actual
  input/output lengths rather than only requested lengths.
- Median/min/max across repeat metrics; latency percentiles are not pooled.
- Software versions, GPU/driver inventory, checkpoint metadata and patch hashes.
- Atomic progress snapshots, overall failure reason, and partial results.

`--json bench results` includes configuration and provenance with the summary.
It marks a trial `eligible_for_comparison` only when the runtime completed and
Slurm reports `COMPLETED`. This indicates a successful performance run, **not
model-quality validation**. The original CLI's stream-event/bucket-derived
peak fields remain in raw JSON but are excluded from aggregate summaries.

An autonomous agent can create an override file, dry-run it, submit one trial,
poll status, and compare the JSON metrics. Keep the suite fingerprint,
checkpoint, data, thinking settings and token budgets fixed when optimizing
one model. Compare throughput together with TTFT/TPOT and actual token counts;
use representative correctness checks before promoting a candidate. Never
rank a failed/partial trial as a fast result.

This provides experiment primitives, not an automatic search or catalog
promotion policy. Give agents explicit limits on trial count, concurrent jobs
and total GPU-hours. The suite's runtime timeout and each profile's Slurm time
limit bound individual allocations; they do not enforce a campaign budget.

The default whole-run limit is 5400 seconds. Readiness and per-case limits cannot
exceed it. After trial overrides are applied, submission rejects a whole-run
limit greater than or equal to the Slurm wall time. Leave additional headroom
(at least five minutes is a useful starting point) for container/Ray setup and
teardown: the Python runner's clock starts after that initial shell setup.

Submission also rejects a requested random input + shared prefix + output budget
that already exceeds an explicitly numeric `--max-model-len`. This is only a
sanity check, not a full-context capacity guarantee: chat formatting adds tokens,
variable lengths can be larger, and memory/concurrency still matter.

Known model-family checks reject ignored Nemotron/GLM thinking switches and
invalid DeepSeek/GLM effort values. They do not certify arbitrary template keys
or custom checkpoint templates. Unknown CLI flags remain the installed vLLM
client's responsibility; its help is checked before model loading.

See the [official vLLM benchmark CLI reference](https://docs.vllm.ai/en/v0.31.0/cli/bench/serve/).

### Upstream checks behind these defaults

These decisions were checked against implementations, not just recipe comments:

- [vLLM v0.31 benchmark driver](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/benchmarks/serve.py)
  and [v0.32 driver](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/benchmarks/serve.py):
  general-length precedence, random EOS forcing, and skipped internal warmup.
- [Custom dataset formatting](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/benchmarks/datasets/datasets.py)
  and [chat request construction](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/benchmarks/lib/endpoint_request_func.py):
  why custom chat workloads skip client templating and why body overrides need checks.
- [DeepSeek V4.1 tokenizer in v0.31](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/tokenizers/deepseek_v41.py):
  thinking aliases and numeric/string reasoning effort.
- [Nemotron template at the measured checkpoint revision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8/blob/9f80cb76c26738e29c4d4d7a30fe882f938a25a6/chat_template.jinja):
  `enable_thinking` and `low_effort`, not a generic `thinking` switch.
- [GLM template at the measured checkpoint revision](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/eb9eb208eb0d988989d07a6a12d0fdeb5f52574a/chat_template.jinja):
  always-thinking generation, `low`/`high` with fallback to `max`, and history clearing.

## Experiment notes

Keep conclusions in the model's Markdown notes under `docs/`, including job IDs,
what changed, results/failures, limitations and the decision. The current
[DeepSeek notes](deepseek-v4.1-notes.md) preserve previous experiments.
`AGENTS.md` tells future agents to read and update these files.

Benchmark jobs already save their suite, serving config, official results,
logs and provenance in the remote trial directory. Retain useful results locally
under `benchmarks/` before scratch expires, for example:

```bash
uv run vec-inf-mn5 --json bench results JOB_ID > benchmarks/JOB_ID.json
```

Use overrides or explicitly select an experimental recipe for new trials:

```bash
uv run vec-inf-mn5 bench run DeepSeek-V4.1-Flash-v0.32-Marlin \
  --experimental --suite examples/benchmarks/deepseek.yaml --wait
```

After validating a configuration, edit the serving YAML directly and explain
why it was kept in the model notes. Leave experimental variants out of the
normal catalog.

The single-node container workflow passed MN5 validation in
[Nemotron job 48147065](nemotron-super-notes.md), including interrupted local
waiting, result retrieval and automatic job cleanup.
