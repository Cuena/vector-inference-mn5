"""Tests for the inference-specific model browser and launcher TUI."""

from __future__ import annotations

from io import StringIO

import pytest
from rich.console import Console
from textual.widgets import Button, DataTable, Input, Static

from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.jobs import JobStatus
from vec_inf.mn5.state import JobRecord
from vec_inf.mn5.tunnel import TunnelAttachment, TunnelStatus
from vec_inf.mn5.ui import (
    ConfirmLaunch,
    MN5App,
    build_launch_status,
    build_model_details,
)


class FakeService:
    """Minimal service used to render the launcher without remote work."""

    config = MN5Config(remote_user="alice", default_model="Qwen-VL")

    def __init__(self) -> None:
        self.job = JobRecord(
            job_id="44057238",
            model_name="Qwen-VL",
            remote_host=self.config.launch_target,
        )
        self.tunnel_active = False
        self.attached_job_id: str | None = None
        self.closed_job_id: str | None = None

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
            {
                "model_name": "Qwen3.8-27B",
                "model_family": "Qwen3.8",
                "model_type": "LLM",
                "num_nodes": 1,
                "gpus_per_node": 4,
            },
        ]

    def list_jobs(self):
        """Return one locally tracked inference launch."""
        return [self.job]

    def list_tunnels(self):
        """Return the managed tunnel when the test attached it."""
        if not self.tunnel_active:
            return []
        return [
            TunnelStatus(
                job_id=self.job.job_id,
                model_name=self.job.model_name,
                local_port=5678,
                pid=4321,
                healthy=True,
                served_models=(self.job.model_name,),
            )
        ]

    def list_sessions(self, limit=None):
        """Return the active launch and its optional managed tunnel."""
        return self.list_jobs(), self.list_tunnels()

    def wait(self, job_id, *, progress=None, cancel_event=None):
        """Report an immediately ready inference server."""
        status = JobStatus(
            job_id=job_id,
            model_name=self.job.model_name,
            slurm_state="RUNNING",
            server_state="READY",
            base_url="http://nid001:8000/v1",
        )
        if progress:
            progress(status)
        return status

    def attach(self, job_id, *, background=False):
        """Create a representative background tunnel."""
        self.attached_job_id = job_id
        self.tunnel_active = True
        return TunnelAttachment(
            job_id=job_id,
            model_name=self.job.model_name,
            local_port=5678,
            pid=4321,
        )

    def close_tunnel(self, job_id=None):
        """Close the representative tunnel without touching the job."""
        self.closed_job_id = job_id
        self.tunnel_active = False
        return [job_id]


def _rendered_text(widget: Static) -> str:
    """Render a Static's Rich content to plain text."""
    stream = StringIO()
    Console(file=stream, width=180, color_system=None).print(widget.content)
    return stream.getvalue()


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
        assert table.row_count == 3
        assert app._selected_model()["model_name"] == "Qwen-VL"  # type: ignore[index]
        assert app.query_one("#launch-selected", Button).label.plain == (
            "Launch model…"
        )
        assert "No launch in progress" in str(
            app.query_one("#launch-status", Static).render()
        )

        filter_input = app.query_one("#filter", Input)
        filter_input.value = "qwen 3.8"
        await pilot.pause()
        assert table.row_count == 1
        assert app._selected_model()["model_name"] == "Qwen3.8-27B"  # type: ignore[index]

        filter_input.value = "small"
        await pilot.pause()
        assert table.row_count == 1
        assert app._selected_model()["model_name"] == "Small-LLM"  # type: ignore[index]
        table.focus()
        await pilot.press("enter")
        assert isinstance(app.screen, ConfirmLaunch)
        assert app.screen.query_one("#confirm-tunnel", Button).has_focus


@pytest.mark.asyncio
async def test_ui_connects_without_accidentally_disconnecting() -> None:
    """Sessions have explicit disconnect; repeated Enter preserves the connection."""
    service = FakeService()
    app = MN5App(service)  # type: ignore[arg-type]

    async with app.run_test() as pilot:
        await pilot.pause(0.1)
        jobs = app.query_one("#jobs", DataTable)
        assert jobs.row_count == 1
        assert app.query_one("#models", DataTable).has_focus
        assert "slurm-launcher job-show 44057238" in str(
            app.query_one("#session-help", Static).render()
        )
        assert app.query_one("#tunnel-action", Button).label.plain == "Open tunnel"

        await pilot.press("t")
        assert jobs.has_focus
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause(0.1)
        assert service.attached_job_id == "44057238"
        assert "TUNNEL ACTIVE" in _rendered_text(
            app.query_one("#launch-status", Static)
        )
        assert "http://127.0.0.1:5678/v1" in str(
            app.query_one("#connection-summary", Static).render()
        )
        assert app.query_one("#tunnel-action", Button).disabled

        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause(0.1)
        assert service.closed_job_id is None
        await pilot.click("#disconnect-tunnel")
        await app.workers.wait_for_complete()
        await pilot.pause(0.1)
        assert service.closed_job_id == "44057238"
        launch_status = _rendered_text(app.query_one("#launch-status", Static))
        assert "TUNNEL CLOSED" in launch_status
        assert "Slurm job was not cancelled" in launch_status


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_session_layout_search_and_reconnect(size, monkeypatch) -> None:
    """Small terminals retain usable controls and search keeps keyboard focus."""
    service = FakeService()
    app = MN5App(service)  # type: ignore[arg-type]
    copied = []
    monkeypatch.setattr(app, "copy_to_clipboard", copied.append)
    async with app.run_test(size=size) as pilot:
        await pilot.press("/")
        await pilot.press("q", "w", "e", "n")
        assert app.query_one("#filter", Input).has_focus
        assert app.query_one("#filter", Input).value == "qwen"
        assert app.query_one("#models", DataTable).row_count == 2
        await pilot.press("t")
        # Search fields own letters; leave the field before using global shortcuts.
        app.action_focus_sessions()
        await pilot.pause()
        unhealthy = TunnelStatus(
            job_id=service.job.job_id,
            model_name=service.job.model_name,
            local_port=5678,
            pid=4321,
            healthy=False,
            served_models=(),
        )
        app._show_sessions([service.job], [unhealthy])
        await pilot.pause()
        assert app.query_one("#tunnel-action", Button).label.plain == "Reconnect"
        assert not app.query_one("#disconnect-tunnel", Button).disabled
        await pilot.click("#copy-endpoint")
        assert copied == ["http://127.0.0.1:5678/v1"]
        for selector in (
            "#tunnel-action",
            "#disconnect-tunnel",
            "#copy-endpoint",
            "#refresh-sessions",
        ):
            button = app.query_one(selector, Button)
            assert button.region.bottom <= size[1] - 1
            assert button.region.right <= size[0]
        app._show_sessions([], [])
        assert app.query_one("#tunnel-action", Button).disabled
        assert app.query_one("#copy-endpoint", Button).disabled
