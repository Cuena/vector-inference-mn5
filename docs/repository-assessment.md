# MN5 launcher assessment and implementation handoff

Reviewed commit `00608a7` on 2026-12-10. Fix multi-node authentication first, then serving submission and readiness. All six findings below can be exercised locally using generated scripts, fake Slurm commands and stub servers. Follow the repository's `AGENTS.md` for any subsequent MN5 experiments.

## 1. High priority — multi-node serving drops the API key

The README tells operators to set `VEC_INF_API_KEY` before launch. Four of the six verified profiles expand that variable inside the Ray head container: both DeepSeek profiles, Kimi-K2.6 and GLM-5.3. The generated head script runs under `--cleanenv`. Only the benchmark branch explicitly forwards the key into the container. A normal multi-node launch can consequently start vLLM without the requested authentication.

**Start in** `vec_inf/client/_slurm_script_generator.py`, especially `_generate_script_content`, `_generate_multinode_vllm_container_launch_cmd` and `_vllm_serve_command_lines`.

**Acceptance check.** Generate a normal multi-node serving script with a dummy key set. Use a clean-environment container stub and capture the head server's arguments. Verify that vLLM receives the exact key, that generated files do not contain the literal key, and that omitting the key still starts the server without an auth argument. Cover single-node and benchmark launches when changing the shared logic.

## 2. High priority — serving submission races job startup and concurrent launches

`ModelLauncher.launch` calls `sbatch` before creating the job-specific log directory and JSON metadata. Slurm needs the output directory at startup, and the batch script reads the JSON to publish the endpoint. A fast start can encounter missing files or partially written JSON. There is also a separate, locally reproduced collision: two launches of the same model in the same second produce the same staging filename. One launcher can move the other's file after Slurm has already accepted its job.

**Start in** `vec_inf/client/_helper.py` (`ModelLauncher.launch`), `vec_inf/client/_slurm_script_generator.py` (`write_to_log_dir`) and `vec_inf/client/_slurm_templates.py` (`write_to_json`). The benchmark submission in `vec_inf/benchmark/submit.py` already stages inputs in a unique directory before calling `sbatch`.

**Acceptance check.** Have a fake scheduler start the job synchronously during submission. Verify its output paths exist, its metadata is complete and its published endpoint remains readable after submission returns. Submit two instances of the same model with a fixed clock and verify each retains its own script and metadata. Exercise status and attach for records created with the previous layout if paths change. Surface the accepted job ID if post-submission bookkeeping fails.

## 3. Medium priority — a warning can prevent attachment to a healthy server

The status monitor scans stderr before probing the endpoint. In a local check, a startup-complete line followed by `WARNING: Failed to export metrics, retrying` produced `FAILED` and zero health probes. The readiness wait then exits while the allocation continues. The [command reference](commands.md#models-and-launch) tells users readiness comes from the health endpoint.

**Start in** `vec_inf/client/_utils.py` (`is_server_running`) and `vec_inf/client/_helper.py` (`ModelStatusMonitor._process_running_state`).

**Acceptance check.** A running job with that warning and a healthy endpoint reports ready. A connection refusal during normal initialization keeps the wait alive. A genuine startup failure still produces actionable diagnostics, and a terminal Slurm state ends the wait.

## 4. Medium priority — comma-containing environment values break container startup

`_generate_env_str` joins all entries into a comma-delimited Singularity `--env` argument. Job **48976866** failed in 21 seconds, before vLLM started, because Singularity split `NCCL_DEBUG_SUBSYS=INIT,ENV`. The retry used a single subsystem. The original value can still trigger the same failure. [Recorded job and retry](glm-5.3-notes.md)

**Start in** `vec_inf/client/_slurm_script_generator.py` (`_generate_env_str`). Account for profile values that intentionally expand Slurm variables, including `$SLURM_JOB_ID` in the Flash-1017 cache paths.

**Acceptance check.** Pass environment values through a representation that preserves commas and spaces, such as individual container environment exports. Verify the environment seen by a stub process for `INIT,ENV`, a value with spaces and a job-specific cache path. Exercise both the head and worker command paths.

## 5. Medium priority — Boolean false enables a serving flag

The serving command builders emit the flag for either Boolean value. The experimental `Qwen3.5-27B` profile specifies `--disable-log-stats: false`, but its generated command includes `--disable-log-stats`. Benchmark preparation rejects the same input as ambiguous.

**Start in** `vec_inf/client/_slurm_script_generator.py` (engine argument loops), `vec_inf/benchmark/submit.py` (`prepare`) and `vec_inf/config/marenostrum5/experimental-models.yaml` (the `Qwen3.5-27B` entry).

**Acceptance check.** Define one documented interpretation for Boolean flags in serving and benchmark preparation. Test the actual argument lists for true, false and an explicit negative flag. Verify the existing Qwen recipe no longer silently enables the flag it sets to false.

## 6. Medium priority — multi-node SGLang ignores its image override

The [configuration guide](configuration.md#serving-catalog) requires SGLang container trials to set an explicit `image_path`. The multi-node generator reads the site default directly. That default is null, so a valid trial can produce a container invocation with `None` as its image.

**Start in** `vec_inf/client/_slurm_script_generator.py` (`_generate_multinode_sglang_launch_cmd`) and `vec_inf/config/marenostrum5/environment.yaml` (`sglang_image_path`).

**Acceptance check.** Render a multi-node SGLang trial with an explicit image and a null site default. Check the image argument used by the per-node launch loop. Keep the missing-image validation for container trials and the virtual-environment path for non-container trials.

## Structure, documentation and CI

- Keep the service boundary shared by the CLI and TUI. Concentrate refactoring on duplicated command construction. The authentication, flag and image bugs each arise where different launch paths render similar commands independently.
- Keep the verified catalog, experimental recipes and benchmark evidence distinct. The serving catalog documents the scope of validation, and the ledger retains failures and workload provenance. During this review, regenerating it in memory reproduced both checked-in outputs exactly across 52 trials and 228 measured case summaries.
- Add a GitHub Actions workflow for the checks in the [contributing guide](contributing.md). At the reviewed commit there was no tracked workflow. Include focused tests that execute generated commands against stubs and inspect the resulting arguments, environment and files. Update the authentication, readiness and flag documentation alongside the implementation.

## Verification baseline

The full suite passed locally with loopback socket access enabled: **432 tests**. Ruff lint and formatting, mypy on `vec_inf/mn5`, the frozen lockfile check and the strict MkDocs build passed. Generated scripts for all **6 verified** and **53 experimental** profiles passed `bash -n`. The findings distinguish local code and generated-script checks from the historical MN5 failure in item 4. The assessment consumed zero GPU-hours.
