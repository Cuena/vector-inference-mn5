"""Tests for the inference-specific model browser and launcher TUI."""

from __future__ import annotations

from io import StringIO

import pytest
from rich.console import Console
from textual.widgets import Button, DataTable, Input, Static

from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.ui import (
    ConfirmLaunch,
    MN5App,
    build_launch_status,
    build_model_details,
)


class FakeService:
    """Minimal service used to render the launcher without remote work."""

    config = MN5Config(remote_user="alice", default_model="Qwen-VL")

    def models(self):
        """Return two representative model entries."""
        return [
            {
                "model_name": "Small-LLM",
                "model_family": "Small",
                "model_type": "LLM",
                "num_nodes": 1,
                "gpus_per_node": 1,
            },
            {
                "model_name": "Qwen-VL",
                "model_family": "Qwen",
                "model_type": "VLM",
                "num_nodes": 1,
                "gpus_per_node": 4,
                "image_path": "/images/qwen.sif",
                "env": {"TMPDIR": "/tmp"},
                "vllm_args": {"--max-model-len": 65536},
            },
        ]


def test_details_show_effective_runtime_and_engine_configuration() -> None:
    """The details pane includes the information needed before launching."""
    model = FakeService().models()[1]
    stream = StringIO()
    console = Console(file=stream, width=140, color_system=None)

    console.print(build_model_details(model, FakeService.config))
    output = stream.getvalue()

    assert "Qwen-VL" in output
    assert "/images/qwen.sif" in output
    assert "/gpfs/scratch/bsc70/users/alice/vec-inf-work" in output
    assert "--max-model-len" in output
    assert "65536" in output
    assert "TMPDIR" in output


def test_launch_status_keeps_job_identity_and_recovery_command_visible() -> None:
    """Queued jobs explain that quitting is safe and how to attach later."""
    stream = StringIO()
    console = Console(file=stream, width=180, color_system=None)

    console.print(
        build_launch_status(
            "QUEUED",
            model_name="Qwen-VL",
            job_id="44057238",
            detail="Waiting for MN5 resources.",
            config=FakeService.config,
        )
    )
    output = stream.getvalue()

    assert "QUEUED" in output
    assert "Job 44057238" in output
    assert "Safe to quit" in output
    assert "attach 44057238" in output
    assert "--wait" not in output
    assert "--background" not in output


def test_failed_launch_status_does_not_claim_job_keeps_running() -> None:
    """A failed banner directs users to evidence instead of promising liveness."""
    stream = StringIO()
    console = Console(file=stream, width=180, color_system=None)

    console.print(
        build_launch_status(
            "FAILED",
            model_name="Kimi-K2.6-Video",
            job_id="44075596",
            detail="Server startup failed.",
            config=FakeService.config,
        )
    )
    output = stream.getvalue()

    assert "Safe to quit" not in output
    assert "slurm-launcher job-show 44075596" in output
    assert "slurm-launcher job-log 44075596 --stream stderr" in output


@pytest.mark.asyncio
async def test_ui_browses_filters_and_confirms_launch() -> None:
    """The normal flow is model selection followed by one confirmation."""
    app = MN5App(FakeService())  # type: ignore[arg-type]

    async with app.run_test() as pilot:
        table = app.query_one("#models", DataTable)
        assert table.row_count == 2
        assert app._selected_model()["model_name"] == "Qwen-VL"  # type: ignore[index]
        assert app.query_one("#launch-selected", Button).label.plain == "Launch…"
        assert "No launch in progress" in str(
            app.query_one("#launch-status", Static).render()
        )

        filter_input = app.query_one("#filter", Input)
        filter_input.value = "small"
        await pilot.pause()
        assert table.row_count == 1
        assert app._selected_model()["model_name"] == "Small-LLM"  # type: ignore[index]

        filter_input.value = ""
        await pilot.pause()
        table.focus()
        await pilot.press("enter")
        assert isinstance(app.screen, ConfirmLaunch)
        assert app.screen.query_one("#confirm-tunnel", Button).has_focus
