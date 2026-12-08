"""Exercise execution and capture overrides without importing CUDA dependencies."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("is_first_stage", [True, False])
@pytest.mark.parametrize("requires_tokens", [True, False])
@pytest.mark.parametrize("runner_name", ["model_runner.py", "cudagraph_utils.py"])
def test_pipeline_stage_respects_raw_token_requirement(
    is_first_stage: bool, requires_tokens: bool, runner_name: str
) -> None:
    """Later stages retain router tokens while ordinary models keep old behavior."""
    runner = (
        Path(__file__).resolve().parents[3]
        / "patches/vllm-0.31.0/pp-raw-input-ids/vllm/v1/worker/gpu"
        / runner_name
    )
    tree = ast.parse(runner.read_text())
    stage_branch = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "not self.is_first_pp_rank"
        and any(
            'model_inputs["input_ids"]' in ast.unparse(stmt)
            or "model_inputs['input_ids']" in ast.unparse(stmt)
            for stmt in node.body
        )
    )
    # Execute the actual input-selection prefix, stopping before allocation
    # and transfer of intermediate tensors (which require a running GPU).
    stage_branch.body = stage_branch.body[:2]
    module = ast.Module(body=[stage_branch], type_ignores=[])
    input_ids, embeddings = object(), object()
    model_inputs = {"input_ids": input_ids, "inputs_embeds": embeddings}
    model = SimpleNamespace(requires_raw_input_tokens=requires_tokens)
    namespace = {
        "self": SimpleNamespace(
            is_first_pp_rank=is_first_stage,
            model=model,
        ),
        "model": model,
        "model_inputs": model_inputs,
        "requires_raw_input_tokens": lambda model: model.requires_raw_input_tokens,
    }
    exec(compile(module, str(runner), "exec"), namespace)

    if is_first_stage or requires_tokens:
        assert model_inputs["input_ids"] is input_ids
    else:
        assert model_inputs["input_ids"] is None
    if is_first_stage:
        assert model_inputs["inputs_embeds"] is embeddings
    else:
        assert model_inputs["inputs_embeds"] is None
