# DeepSeek-V4.1-Flash-1017 Round 2 Trials (`acc_debug`, sequential)

Completed on 2026-12-07 on top of Round 1 winner **49494457** (`vLLM 0.34.0 +
Marlin MoE + max_num_batched_tokens=8192 + nccl-ib-tree`). Total Round 2 cost:
**89m07s / 11.88 GPU-hours** (11.91 GPU-h incl. extern).

| Order | File | Job ID | State | Change | Decision & Key Evidence |
| --- | --- | --- | --- | --- | --- |
| 1 | `01-extensible-kv.yaml` | `49829522` | `COMPLETED` (27m08s) | Drop `--disable-extensible-kv-cache` & `--gpu-memory-utilization`; `NCCL_DEBUG=WARN` | **KEEP:** +15.3% KV cache (`13.75 → 15.86 GiB/GPU`, `15.34× → 17.68×` at 262K), matched speed, 0 OOMs |
| 2 | `02-nccl-ll128.yaml` | `49830881` | `FAILED` (07m13s) | Add `NCCL_PROTO=LL128` vs #1 | **REJECT:** NCCL invalid usage on `AllGather(ncclInt8)` over 2-node IB (`LL128` unsupported across IB) |
| 3 | `03-nccl-symm-mem.yaml` | `49833496` | `COMPLETED` (27m34s) | Add `VLLM_USE_NCCL_SYMM_MEM=1` vs #1 (`NCCL_DEBUG=INFO`) | **REJECT:** Activated (`RMA_IB_PROXY`), but regressed TTFT on all cases (+8.6–18.9%) and C4/C16 throughput (−2.8% / −3.8%) |
| 4 | `04-serving-promotion-check.yaml` | `49834247` | `COMPLETED` (27m12s) | #1 + `--enable-prefix-caching: true` + `--stream-interval: 8` | **PASS:** 636/636 requests, 0 failures, `15.86 GiB/GPU` KV (`17.68×`), 86–96% prefix hit rate on repeated tasks, no cold-prompt overhead |
