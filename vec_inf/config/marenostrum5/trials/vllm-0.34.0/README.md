# vLLM 0.34 MN5 trial overrides

Opt-in benchmark overrides; the verified serving catalog remains on 0.33.
After initial preparation-only instructions, the user authorized a direct
DeepSeek benchmark and cache-fix retry. Job **49163013** passed all 636 measured
requests; performance is mixed, so no serving promotion. No further GPU work
is authorized by these example commands. The subsequently user-authorized
8192-token prefill trial **49171959** also passed 636 requests: long-input TTFT
improved 12–13% versus the 4096-token 0.34 run, with reduced KV headroom.
It is the preferred opt-in long-prompt trial, not a serving promotion.
Image build, source review and current validation status:
[upgrade record](../../../../../docs/vllm-0.34.0-upgrade.md).

| Override | Base profile | Purpose |
| --- | --- | --- |
| `deepseek-1017-marlin.yaml` | `DeepSeek-V4.1-Flash-1017` | Archived failed baseline 49161891: shared Humming cache; use cache-isolated override |
| `deepseek-1017-marlin-local-cache.yaml` | `DeepSeek-V4.1-Flash-1017` | Passed 49163013: Marlin, cache off, old KV sizing, per-job/node-local Humming cache/temp |
| `deepseek-1017-marlin-prefill8192.yaml` | `DeepSeek-V4.1-Flash-1017` | Passed 49171959: TTFT 12–13% lower, less KV headroom; only budget 4096 → 8192 |
| `deepseek-1017-extensible-kv.yaml` | `DeepSeek-V4.1-Flash-1017` | Same candidate, extensible KV on at existing 0.9 cap |
| `llama-3b.yaml` | `Llama-3.2-3B-Instruct` | Old 16-token blocks and old KV sizing |
| `glm-5.3.yaml` | Experimental `GLM-5.3` | TP16/MTP5, old 64-token blocks and old KV sizing |

DeepSeek preserves checkpoint, TP8/EP, CPU Engram, DSpark3, context and scheduler
limits. Baseline model-specific block sizes remain automatically selected and
must be recorded from startup. Do not use these overrides with the original
0.31 `DeepSeek-V4.1-Flash` profile: its version-specific Python patch mounts
cannot be used with 0.34. No Hopper specialized-decode flag is enabled.

The image is verified at the shared scratch path. Preview the working override
without submitting a job from the repository root:

```bash
uv run vec-inf-mn5 bench run DeepSeek-V4.1-Flash-1017 \
  --suite benchmarks/deepseek-v4.1-flash-1017/2026-11-02/suite.yaml \
  --overrides vec_inf/config/marenostrum5/trials/vllm-0.34.0/deepseek-1017-marlin-local-cache.yaml \
  --dry-run
```

A remote dry run requires the new override/source files to be synced/staged to
that checkout first. Local preflight outputs are archived under
`benchmarks/vllm-0.34.0/2026-11-17/`. The 0.33 control keeps its old readonly
benchmark dependency bundle; 0.34 includes benchmark extras in the SIF and uses
no old `PYTHONPATH` injection. Use identical suites and compare actual token
lengths, cache behavior and failures. GPU smoke alone cannot promote the
DeepSeek multinode profile or establish a speedup.

The archived `*.local-preview.sbatch` / `*.local-resolved.json` files are
local resolver evidence only: their source/home/user expansion belongs to the
local machine. **Do not submit those previews.** The benchmark command must
regenerate configuration and stage its immutable runtime/inputs on MN5.
`validate-image.sbatch` is a historical preparation artifact; no separate smoke
job is needed. Other model/extensible-KV overrides remain unvalidated.
