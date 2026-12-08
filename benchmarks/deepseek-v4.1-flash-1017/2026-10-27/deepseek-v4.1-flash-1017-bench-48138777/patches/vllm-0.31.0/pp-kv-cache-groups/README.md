# vLLM 0.31.0: allocate only the current pipeline stage's cache layers

Job 47352126 passed weight loading and memory profiling with the raw-token
overrides, then failed during `initialize_kv_cache`:

```text
vllm/v1/worker/utils.py:432 in allocate_kv_cache
    group_id, group = next(... if layer_name in group.layer_names)
StopIteration
```

This matches upstream [issue #54711](https://github.com/vllm-project/vllm/issues/54711).
The correction follows [PR #54793](https://github.com/vllm-project/vllm/pull/54793),
whose original fix commit is `605974b8ccb4c2335a88fdaa67e786c3c90d7573`.
The PR was open when checked on 2026-10-15; this is a local adaptation of
that proposed fix, not a merged upstream backport.

An empty projected group retains its global `UniformTypeKVCacheSpecs` map.
The original planner iterates that map without filtering, creating tensors
for other stages' layers. The allocator cannot associate those layers with
any local group. The override filters the map against `group.layer_names`.
It preserves group ordering and identity for distributed bookkeeping and
keeps all local cache tensors; it does not swallow the allocator exception.

Source copied from the deployed `vllm_openai_0.31.0-cu130-ray.sif`:

- Image SHA256: `6b5f0cf566898a0284896d0412fdcab031c376708cce118fa00944881621e397`
- Original planner SHA256: `1b20c836aece4982dd87f7e06e14f5ae07a1fc2636101074cfad11584b1a0dcf`
- Target: `/usr/local/lib/python3.12/dist-packages/vllm/v1/core/kv_cache_utils.py`
- Minimal difference: `planner.patch`

The V4.1 YAML selects this file through a read-only bind. Sync this directory
alongside `pp-raw-input-ids` and the YAML before launching. No image rebuild
is needed. Do not use this full planner file with another image/version.

`validate_cpu.py` was run inside the deployed stock image with its real
spec classes, planner helpers, and allocator. The original planner reproduced
`StopIteration`; the candidate function then planned and allocated CPU
tensors correctly for empty projected, partially projected, ordinary, and
all-local uniform groups. The check also preserves the original group list.
Run it before binding the replacement over the installed planner:

```bash
python validate_cpu.py /path/to/pp-kv-cache-groups/vllm/v1/core/kv_cache_utils.py
```

These checks do not validate GPU allocation, final CUDA-graph capture,
serving correctness, or measured context capacity. Those require another
allocation. Keep the existing non-speculative TP8/PP2 settings for that check.
