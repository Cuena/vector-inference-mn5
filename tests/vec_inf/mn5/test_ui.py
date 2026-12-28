"""Tests for the inference-specific model browser and launcher TUI."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from io import StringIO
from threading import Event

import pytest
from rich.console import Console
from textual.widgets import Button, Collapsible, DataTable, Input, Static, TabbedContent

from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.jobs import JobStatus, WaitCancelledError
from vec_inf.mn5.service import SessionRefreshError
from vec_inf.mn5.state import JobRecord
from vec_inf.mn5.tunnel import TunnelAttachment, TunnelStatus
from vec_inf.mn5.ui import (
    ConfirmLaunch,
    MN5App,
    ModelConfiguration,
    ModelDetails,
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
                "vocab_size": 1000,
                "model_type": "LLM",
                "num_nodes": 1,
                "gpus_per_node": 1,
            },
            {
                "model_name": "Qwen-VL",
                "model_family": "Qwen",
                "vocab_size": 1000,
                "model_type": "VLM",
                "num_nodes": 1,
                "gpus_per_node": 4,
                "image_path": "/images/qwen.sif",
                "env": {"TMPDIR": "/tmp"},
                "vllm_args": {
                    "--max-model-len": 65536,
                    "--tensor-parallel-size": 4,
                    "--max-num-seqs": 16,
                },
            },
            {
                "model_name": "Qwen3.8-27B",
                "model_family": "Qwen3.8",
                "vocab_size": 1000,
                "vllm_args": {"--tensor-parallel-size": 4},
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
    assert "GPUs" in output
    assert "4 (1 × 4)" in output
    assert "Context" in output
    assert "65,536" in output
    assert "Max seqs" in output
    assert "qwen.sif" in output
    assert "Paths (4)" in output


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
        row = table.get_row_at(1)[0]
        assert row.plain.splitlines() == ["Qwen-VL", "VLM · 4 GPUs · 65K ctx"]
        assert any(span.style == "bold" for span in row.spans)
        assert any(span.style == "dim" for span in row.spans)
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
        await pilot.press("escape")


@pytest.mark.asyncio
async def test_ui_connects_without_accidentally_disconnecting() -> None:
    """Sessions have explicit disconnect; repeated Enter preserves the connection."""
    service = FakeService()
    app = MN5App(service)  # type: ignore[arg-type]

    async with app.run_test() as pilot:
        await pilot.pause(0.1)
        jobs = app.query_one("#jobs", DataTable)
        assert jobs.row_count == 1
        job_row = jobs.get_row_at(0)
        assert job_row[0].plain == "Qwen-VL\nJob 44057238"
        assert job_row[1].plain == "○ No local tunnel"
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
        tunnel_action = app.query_one("#tunnel-action", Button)
        assert tunnel_action.disabled
        assert not tunnel_action.display
        assert jobs.get_row_at(0)[1].plain == "● Connected"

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
        assert tunnel_action.display
        assert tunnel_action.label.plain == "Open tunnel"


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
        assert app.query_one("#filter", Input).value == "qwent"
        assert app.query_one(TabbedContent).active == "models-tab"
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
            if not button.display:
                continue
            assert button.region.bottom <= size[1] - 1
            assert button.region.right <= size[0]
        app._show_sessions([], [])
        assert app.query_one("#tunnel-action", Button).disabled
        assert app.query_one("#copy-endpoint", Button).disabled


@pytest.mark.asyncio
async def test_layout_adapts_when_terminal_is_resized() -> None:
    """Lists, connection controls, and model details survive live resizing."""
    service = FakeService()
    service.tunnel_active = True
    app = MN5App(service)  # type: ignore[arg-type]
    async with app.run_test(size=(140, 42)) as pilot:
        await app.workers.wait_for_complete()
        for width, height in ((140, 42), (80, 24), (60, 20), (120, 28)):
            await pilot.resize_terminal(width, height)
            app.action_focus_sessions()
            await pilot.pause()
            panel = app.query_one("#session-pane")
            assert panel.region.bottom <= app.query_one("#operation-bar").region.y
            for selector in (
                "#tunnel-action",
                "#disconnect-tunnel",
                "#copy-endpoint",
                "#refresh-sessions",
            ):
                button = app.query_one(selector, Button)
                if not button.display:
                    continue
                assert panel.region.contains_region(button.region)
            await pilot.click("#copy-endpoint")
            app.action_focus_models()
            await pilot.pause()
            assert app.query_one("#details-pane").display == (width >= 110)
            if width < 110:
                await pilot.click("#model-details")
                assert isinstance(app.screen, ModelDetails)
                await pilot.press("escape")
            assert app._selected_model()["model_name"] == "Qwen-VL"


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(60, 20), (80, 24), (120, 40)])
async def test_launch_dialog_keeps_all_choices_visible(size) -> None:
    """A small terminal scrolls the summary while keeping every action available."""
    app = MN5App(FakeService())  # type: ignore[arg-type]
    async with app.run_test(size=size) as pilot:
        await app.workers.wait_for_complete()
        app.action_confirm_launch()
        await pilot.pause()
        dialog = app.screen.query_one("#confirm-dialog")
        for selector in ("#confirm-tunnel", "#confirm-only", "#confirm-cancel"):
            button = app.screen.query_one(selector, Button)
            assert dialog.content_region.contains_region(button.region)
        await pilot.click("#confirm-cancel")
        assert not isinstance(app.screen, ConfirmLaunch)


class WaitingService(FakeService):
    """Hold readiness polling until the user stops the local wait."""

    def __init__(self) -> None:
        super().__init__()
        self.wait_started = Event()

    def launch(self, model_name, *, progress=None):
        """Return a new tracked job without contacting Slurm."""
        self.job = JobRecord(
            job_id="44057239",
            model_name=model_name,
            remote_host=self.config.launch_target,
        )
        return self.job

    def wait(self, job_id, *, progress=None, cancel_event=None):
        """Report a queued job and wait for cooperative cancellation."""
        if progress:
            progress(
                JobStatus(
                    job_id=job_id,
                    model_name=self.job.model_name,
                    slurm_state="PENDING",
                    server_state="UNKNOWN",
                    reason="Resources",
                )
            )
        self.wait_started.set()
        if cancel_event is not None and cancel_event.wait(5):
            raise WaitCancelledError
        raise TimeoutError("Test did not stop readiness polling")


@pytest.mark.asyncio
@pytest.mark.parametrize("new_launch", [False, True])
async def test_stop_waiting_keeps_job_and_allows_reconnecting(new_launch) -> None:
    """Stopping a local wait unlocks controls and never opens or closes a tunnel."""
    service = WaitingService()
    app = MN5App(service)  # type: ignore[arg-type]
    async with app.run_test(size=(80, 24)) as pilot:
        await app.workers.wait_for_complete()
        if new_launch:
            app._confirmed(service.models()[1], "tunnel")
        else:
            app.action_focus_sessions()
            app.action_attach_selected()
        assert await asyncio.to_thread(service.wait_started.wait, 2)
        await pilot.pause()
        assert app.query_one("#stop-waiting", Button).display
        assert "Queued on MN5" in _rendered_text(
            app.query_one("#connection-summary", Static)
        )
        assert app._selected_job().job_id == service.job.job_id
        await pilot.click("#stop-waiting")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "WAIT STOPPED" in _rendered_text(app.query_one("#launch-status", Static))
        assert not app._busy
        assert not app.query_one("#stop-waiting", Button).display
        assert service.attached_job_id is None
        assert service.closed_job_id is None
        service.wait = lambda *args, **kwargs: FakeService.wait(
            service, *args, **kwargs
        )
        app.action_attach_selected()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert service.attached_job_id == service.job.job_id


@pytest.mark.asyncio
async def test_session_selection_and_stale_refresh_preserve_other_tunnels() -> None:
    """Refresh keeps the selected job and old snapshots cannot undo an operation."""
    service = FakeService()
    service.tunnel_active = True
    app = MN5App(service)  # type: ignore[arg-type]
    async with app.run_test() as pilot:
        await app.workers.wait_for_complete()
        other = JobRecord(
            job_id="44057239",
            model_name="Small-LLM",
            remote_host=service.config.launch_target,
        )
        app._show_sessions([service.job, other], service.list_tunnels())
        jobs = app.query_one("#jobs", DataTable)
        jobs.move_cursor(row=1)
        await pilot.pause()
        app._show_sessions([other, service.job], service.list_tunnels())
        assert app._selected_job().job_id == other.job_id
        assert app.query_one("#disconnect-tunnel", Button).disabled
        revision = app._session_revision
        app._set_busy(True)
        app._apply_session_refresh(revision, [], [], None)
        assert jobs.row_count == 2
        assert service.job.job_id in app._tunnels_by_job
        app._set_busy(False)


@pytest.mark.asyncio
async def test_tunnel_failure_offers_retry_without_claiming_the_job_failed(
    monkeypatch,
) -> None:
    """A local connection failure keeps the remote job identity and recovery path."""
    service = FakeService()

    def fail_attach(*args, **kwargs):
        raise RuntimeError("SSH connection refused")

    monkeypatch.setattr(service, "attach", fail_attach)
    app = MN5App(service)  # type: ignore[arg-type]
    async with app.run_test() as pilot:
        await app.workers.wait_for_complete()
        app.action_focus_sessions()
        app.action_attach_selected()
        await app.workers.wait_for_complete()
        await pilot.pause()
        output = _rendered_text(app.query_one("#launch-status", Static))
        assert "TUNNEL ERROR" in output
        assert "SSH connection refused" in output
        assert "attach 44057238" in output
        assert not app.query_one("#tunnel-action", Button).disabled
        assert service.closed_job_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize("partial_snapshot", [False, True])
async def test_failed_refresh_invalidates_connected_state_and_allows_cleanup(
    monkeypatch, partial_snapshot
) -> None:
    """A failed scheduler lookup cannot resurrect a closed tunnel or healthy badge."""
    service = FakeService()
    service.tunnel_active = True
    app = MN5App(service)  # type: ignore[arg-type]

    def fail_refresh(limit=None):
        if partial_snapshot:
            raise SessionRefreshError(
                "squeue failed",
                [service.job] if service.tunnel_active else [],
                service.list_tunnels(),
            )
        raise RuntimeError("squeue failed")

    async with app.run_test() as pilot:
        app.action_focus_sessions()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "Connected" in _rendered_text(
            app.query_one("#connection-summary", Static)
        )
        app._set_launch_status("TUNNEL ACTIVE", job_id=service.job.job_id)
        await pilot.pause()
        monkeypatch.setattr(service, "list_sessions", fail_refresh)
        await pilot.click("#refresh-sessions")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "Status unavailable" in _rendered_text(
            app.query_one("#connection-summary", Static)
        )
        assert "STATUS UNAVAILABLE" in _rendered_text(
            app.query_one("#launch-status", Static)
        )
        assert "Unverified" in app.query_one("#jobs", DataTable).get_row_at(0)[1].plain
        assert app.query_one("#copy-endpoint", Button).disabled
        assert app.query_one("#tunnel-action", Button).disabled
        assert not app.query_one("#disconnect-tunnel", Button).disabled
        app.action_attach_selected()
        assert service.attached_job_id is None

        await pilot.click("#disconnect-tunnel")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert service.closed_job_id == service.job.job_id
        assert service.job.job_id not in app._tunnels_by_job
        assert app.query_one("#disconnect-tunnel", Button).disabled
        assert "Connected" not in _rendered_text(
            app.query_one("#connection-summary", Static)
        )
        monkeypatch.setattr(service, "list_sessions", lambda limit=None: ([], []))
        await pilot.click("#refresh-sessions")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app.query_one("#jobs", DataTable).row_count == 0
        assert app._session_error is None


@pytest.mark.asyncio
async def test_filter_keyboard_flow_moves_to_catalog_and_clears() -> None:
    """Search moves into the catalog with Down/Enter and clears with Escape."""
    app = MN5App(FakeService())  # type: ignore[arg-type]
    async with app.run_test(size=(120, 40)) as pilot:
        await app.workers.wait_for_complete()
        filter_input = app.query_one("#filter", Input)
        models = app.query_one("#models", DataTable)

        await pilot.press("/")
        assert filter_input.has_focus
        await pilot.press("3", ".", "8")
        assert filter_input.value == "3.8"
        assert models.row_count == 1
        await pilot.press("down")
        assert models.has_focus
        assert app._selected_model()["model_name"] == "Qwen3.8-27B"  # type: ignore[index]

        await pilot.press("/")
        await pilot.press("q", "w", "e", "n")
        assert filter_input.value == "qwen"
        await pilot.press("enter")
        assert models.has_focus
        assert app._selected_model()["model_name"] == "Qwen-VL"  # type: ignore[index]
        await pilot.press("enter")
        assert isinstance(app.screen, ConfirmLaunch)
        await pilot.press("escape")

        await pilot.press("/")
        assert filter_input.value == "qwen"
        await pilot.press("escape")
        assert filter_input.value == ""
        assert models.has_focus
        assert models.row_count == 3


@pytest.mark.asyncio
async def test_filter_typing_does_not_trigger_shortcuts() -> None:
    """Letters and digits stay in the search field instead of switching tabs."""
    service = FakeService()
    app = MN5App(service)  # type: ignore[arg-type]
    async with app.run_test(size=(120, 40)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.press("/")
        await pilot.press("2", "j", "d", "o", "k", "1")
        filter_input = app.query_one("#filter", Input)
        assert filter_input.has_focus
        assert filter_input.value == "2jdok1"
        assert app.query_one(TabbedContent).active == "models-tab"
        assert service.attached_job_id is None
        assert service.closed_job_id is None
        await pilot.press("escape")
        assert app.query_one("#models", DataTable).row_count == 3


@pytest.mark.asyncio
async def test_sessions_shortcuts_and_vim_navigation(monkeypatch) -> None:
    """Session keys act on the selected launch and tables support j/k navigation."""
    service = FakeService()
    app = MN5App(service)  # type: ignore[arg-type]
    copied: list[str] = []
    monkeypatch.setattr(app, "copy_to_clipboard", copied.append)
    async with app.run_test(size=(120, 40)) as pilot:
        await app.workers.wait_for_complete()
        models = app.query_one("#models", DataTable)
        start_row = models.cursor_coordinate.row
        await pilot.press("j")
        assert models.cursor_coordinate.row == start_row + 1
        await pilot.press("k")
        assert models.cursor_coordinate.row == start_row

        await pilot.press("2")
        assert app.query_one(TabbedContent).active == "sessions-tab"
        jobs = app.query_one("#jobs", DataTable)
        assert jobs.has_focus
        other = JobRecord(
            job_id="44057239",
            model_name="Small-LLM",
            remote_host=service.config.launch_target,
        )
        app._show_sessions([service.job, other], [])
        await pilot.pause()
        jobs.move_cursor(row=0)
        await pilot.pause()
        assert app._selected_job().job_id == service.job.job_id  # type: ignore[union-attr]
        await pilot.press("j")
        await pilot.pause()
        assert app._selected_job().job_id == other.job_id  # type: ignore[union-attr]
        await pilot.press("k")
        await pilot.pause()
        assert app._selected_job().job_id == service.job.job_id  # type: ignore[union-attr]

        await pilot.press("o")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert service.attached_job_id == service.job.job_id
        assert not app.query_one("#tunnel-action", Button).display
        await pilot.press("c")
        await pilot.pause()
        assert copied == ["http://127.0.0.1:5678/v1"]
        revision = app._session_revision
        await pilot.press("r")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app._session_revision == revision + 1
        await pilot.press("d")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert service.closed_job_id == service.job.job_id
        assert service.tunnel_active is False

        await pilot.press("1")
        assert app.query_one(TabbedContent).active == "models-tab"
        assert models.has_focus


@pytest.mark.asyncio
async def test_finished_job_with_leftover_tunnel_is_not_connected() -> None:
    """Even a responding API cannot prove that its original Slurm job is active."""
    service = FakeService()
    service.tunnel_active = True
    app = MN5App(service)  # type: ignore[arg-type]
    async with app.run_test() as pilot:
        app.action_focus_sessions()
        await app.workers.wait_for_complete()
        await pilot.pause()
        tunnel = replace(service.list_tunnels()[0], job_active=False)
        app._set_launch_status("TUNNEL ACTIVE", job_id=service.job.job_id)
        app._show_sessions([service.job], [tunnel])
        await pilot.pause()
        summary = _rendered_text(app.query_one("#connection-summary", Static))
        assert "Job no longer active in Slurm" in summary
        assert "Connected" not in summary
        assert "JOB INACTIVE" in _rendered_text(app.query_one("#launch-status", Static))
        assert app.query_one("#tunnel-action", Button).disabled
        assert app.query_one("#copy-endpoint", Button).disabled
        assert not app.query_one("#disconnect-tunnel", Button).disabled
        await pilot.press("enter")
        assert service.attached_job_id is None


@pytest.mark.asyncio
async def test_initial_scheduler_failure_preserves_local_tunnel_cleanup(monkeypatch):
    """A fresh UI can close an observed local tunnel while Slurm is unreachable."""
    service = FakeService()
    service.tunnel_active = True

    def fail_refresh(limit=None):
        raise SessionRefreshError(
            "SSH unavailable", [service.job], service.list_tunnels()
        )

    monkeypatch.setattr(service, "list_sessions", fail_refresh)
    app = MN5App(service)  # type: ignore[arg-type]
    async with app.run_test() as pilot:
        app.action_focus_sessions()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "Status unavailable" in _rendered_text(
            app.query_one("#connection-summary", Static)
        )
        assert not app.query_one("#disconnect-tunnel", Button).disabled
        assert app.query_one("#copy-endpoint", Button).disabled


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 40)])
async def test_configuration_sections_expand_with_mouse_and_keyboard(size) -> None:
    """Resources stay visible while optional sections work in both detail views."""
    app = MN5App(FakeService())  # type: ignore[arg-type]
    async with app.run_test(size=size) as pilot:
        await app.workers.wait_for_complete()
        if size[0] < 110:
            app.action_model_details()
        await pilot.pause()
        details = app.screen.query_one(ModelConfiguration)
        sections = list(details.query(Collapsible))
        assert [section.title for section in sections] == [
            "Paths (4)",
            "Environment (1)",
            "vLLM arguments (3)",
        ]
        assert all(section.collapsed for section in sections)
        summary = _rendered_text(details.query_one(".detail-summary", Static))
        assert "GPUs" in summary
        assert "4 (1 × 4)" in summary
        assert "Context" in summary
        assert "65,536" in summary
        assert "Max seqs" in summary
        assert "qwen.sif" in summary
        paths = sections[0]
        paths.query_one("CollapsibleTitle").focus()
        await pilot.press("enter")
        await pilot.pause()
        assert not paths.collapsed
        path_content = paths.query_one(".detail-section", Static)
        assert path_content.region.height > 0
        assert "/images/qwen.sif" in _rendered_text(path_content)
        await pilot.press("enter")
        await pilot.pause()
        assert paths.collapsed
        assert path_content.region.height == 0
        await pilot.click(sections[1].query_one("CollapsibleTitle"))
        await pilot.pause()
        assert not sections[1].collapsed
        assert "TMPDIR" in _rendered_text(
            sections[1].query_one(".detail-section", Static)
        )
        if isinstance(app.screen, ModelDetails):
            await pilot.press("escape")
        table = app.query_one("#models", DataTable)
        table.focus()
        await pilot.press("enter")
        assert isinstance(app.screen, ConfirmLaunch)
        await pilot.press("escape")


@pytest.mark.asyncio
async def test_configuration_does_not_keep_stale_sections_after_search() -> None:
    """Changing models resets disclosures and an empty search hides old details."""
    app = MN5App(FakeService())  # type: ignore[arg-type]
    async with app.run_test(size=(120, 40)) as pilot:
        await app.workers.wait_for_complete()
        details = app.query_one("#details", ModelConfiguration)
        paths = details.query_one(Collapsible)
        paths.collapsed = False
        app.query_one("#filter", Input).value = "small"
        await pilot.pause()
        assert paths.collapsed
        assert "Small-LLM" in _rendered_text(
            details.query_one(".detail-summary", Static)
        )
        assert "qwen.sif" not in _rendered_text(
            paths.query_one(".detail-section", Static)
        )
        app.query_one("#filter", Input).value = "no-matching-model"
        await pilot.pause()
        assert all(not section.display for section in details.query(Collapsible))
        assert "No matching models" in _rendered_text(
            details.query_one(".detail-summary", Static)
        )
        app.query_one("#filter", Input).value = "qwen-vl"
        await pilot.pause()
        assert all(section.display for section in details.query(Collapsible))
        assert all(section.collapsed for section in details.query(Collapsible))


@pytest.mark.asyncio
async def test_closed_inactive_tunnel_wording_and_banner_recovery(monkeypatch) -> None:
    """Disconnecting an inactive job clears back to live status."""
    service = FakeService()
    active_job = JobRecord(
        job_id="50421740",
        model_name="Qwen-VL",
        remote_host=service.config.launch_target,
    )
    inactive_job = JobRecord(
        job_id="50420431",
        model_name="Small-LLM",
        remote_host=service.config.launch_target,
    )
    active_tunnel = TunnelStatus(
        job_id=active_job.job_id,
        model_name=active_job.model_name,
        local_port=5679,
        pid=4321,
        healthy=True,
        job_active=True,
        served_models=(active_job.model_name,),
    )
    inactive_tunnel = TunnelStatus(
        job_id=inactive_job.job_id,
        model_name=inactive_job.model_name,
        local_port=5678,
        pid=4320,
        healthy=False,
        job_active=False,
        served_models=(),
    )
    tunnels = [active_tunnel, inactive_tunnel]

    def list_sessions(limit=None):
        jobs = (
            [active_job, inactive_job]
            if any(t.job_id == inactive_job.job_id for t in tunnels)
            else [active_job]
        )
        return jobs, list(tunnels)

    def close_tunnel(job_id=None):
        tunnels[:] = [t for t in tunnels if t.job_id != job_id]
        return [job_id]

    monkeypatch.setattr(service, "list_sessions", list_sessions)
    monkeypatch.setattr(service, "close_tunnel", close_tunnel)

    app = MN5App(service)  # type: ignore[arg-type]
    async with app.run_test(size=(120, 40)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.press("2")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "2 sessions · 1 connected" in _rendered_text(
            app.query_one("#session-title", Static)
        )

        # Select the inactive job and disconnect its leftover tunnel.
        await pilot.press("j")
        await pilot.pause()
        await pilot.press("d")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert "1 session · 1 connected" in _rendered_text(
            app.query_one("#session-title", Static)
        )
        # Cursor moved onto the remaining active session, recovering the live banner.
        live_banner = _rendered_text(app.query_one("#launch-status", Static))
        assert "TUNNEL ACTIVE" in live_banner
        assert "50421740" in live_banner
        assert "5679" in live_banner

        # Also verify closing an inactive tunnel with no remaining live tunnel
        # shows accurate inactive wording and clears on tab switch.
        tunnels[:] = [inactive_tunnel]
        monkeypatch.setattr(
            service, "list_sessions", lambda limit=None: ([inactive_job], list(tunnels))
        )
        await pilot.press("r")
        await app.workers.wait_for_complete()
        await pilot.pause()
        await pilot.press("d")
        await app.workers.wait_for_complete()
        await pilot.pause()
        closed_banner = _rendered_text(app.query_one("#launch-status", Static))
        assert "TUNNEL CLOSED" in closed_banner
        assert "job was already inactive" in closed_banner

        await pilot.press("1")
        await pilot.pause()
        idle_banner = _rendered_text(app.query_one("#launch-status", Static))
        assert "No launch in progress" in idle_banner
