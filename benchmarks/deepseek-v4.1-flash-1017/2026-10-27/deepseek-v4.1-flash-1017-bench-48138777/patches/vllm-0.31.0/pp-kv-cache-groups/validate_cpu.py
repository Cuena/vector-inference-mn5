"""Validate the cache-planner override using the installed vLLM and CPU tensors.

Run in the stock 0.31.0 image with this directory mounted, before overriding
the installed cache planner:
    python validate_cpu.py /path/to/pp-kv-cache-groups/vllm/v1/core/kv_cache_utils.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.v1.core import kv_cache_utils as planner
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    KVCacheLayout,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.utils import allocate_kv_cache


def validate(candidate_source: str) -> None:
    """Reproduce the stock failure and allocate corrected plans on CPU."""
    layout = KVCacheLayout.BLHNC
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: layout,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=0,
        ),
    )
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.float16
    )
    remote_uniform = UniformTypeKVCacheSpecs(
        block_size=16, kv_cache_specs={"remote.layer": spec}
    )
    groups = [
        KVCacheGroupSpec([], remote_uniform),
        KVCacheGroupSpec(["local.layer"], spec),
    ]
    budget = spec.page_size_bytes * 4
    original = planner.get_kv_cache_config_from_groups(config, groups, budget)
    try:
        allocate_kv_cache(original, torch.device("cpu"), layout)
    except StopIteration:
        print("Reproduced StopIteration with the installed planner.", flush=True)
    else:
        raise AssertionError("Installed planner did not reproduce the reported bug")

    tree = ast.parse(candidate_source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "get_kv_cache_config_from_groups"
    )
    source = ast.get_source_segment(candidate_source, function)
    assert source is not None
    namespace = vars(planner).copy()
    exec("from __future__ import annotations\n" + source, namespace)
    candidate = namespace[function.name]

    mixed_uniform = UniformTypeKVCacheSpecs(
        block_size=16, kv_cache_specs={"remote.layer": spec, "local.layer": spec}
    )
    cases = {
        "empty projected group": groups,
        "partial projected group": [KVCacheGroupSpec(["local.layer"], mixed_uniform)],
        "ordinary group": [KVCacheGroupSpec(["local.layer"], spec)],
        "all-local uniform group": [
            KVCacheGroupSpec(["remote.layer", "local.layer"], mixed_uniform)
        ],
    }
    for label, projected in cases.items():
        result = candidate(config, projected, budget)
        expected = {name for group in projected for name in group.layer_names}
        assert {
            name for tensor in result.kv_cache_tensors for name in tensor.layers
        } == (expected)
        assert result.kv_cache_groups is projected  # Keep global group identities.
        caches = allocate_kv_cache(result, torch.device("cpu"), layout)
        assert set(caches) == expected
        assert result.num_blocks > 0
        print(f"CPU planning and allocation passed: {label}.", flush=True)


if __name__ == "__main__":
    validate(Path(sys.argv[1]).read_text())
