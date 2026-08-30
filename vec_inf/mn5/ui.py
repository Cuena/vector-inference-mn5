"""Interactive model browser and launcher for the MN5 inference workflow."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import Button, DataTable, Footer, Header, Input, Static
from textual.worker import get_current_worker

from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.jobs import JobStatus, WaitCancelledError
from vec_inf.mn5.service import MN5Service, resolve_model_profile
from vec_inf.mn5.state import JobRecord
from vec_inf.mn5.tunnel import TunnelStatus


LaunchMode = Literal["tunnel", "only"]


PHASE_STYLES = {
    "PREPARING": "#996600",
    "SUBMITTED": "#005588",
    "QUEUED": "#996600",
    "STARTING": "#996600",
    "READY": "#1a7a3a",
    "OPENING TUNNEL": "#005588",
    "TUNNEL ACTIVE": "#1a7a3a",
    "TUNNEL CLOSED": "#555566",
    "TUNNEL ERROR": "#b32d2d",
    "FAILED": "#b32d2d",
}


@dataclass(frozen=True)
class EffectiveModel:
    """Catalog entry combined with site and user defaults for display."""

    values: dict[str, Any]
    image: str
    weights: str


def resolve_effective_model(model: dict[str, Any], config: MN5Config) -> EffectiveModel:
    """Resolve the configuration values that the remote launcher will receive."""
    values = resolve_model_profile(model, config)
    return EffectiveModel(
        values=values,
        image=str(values["image_path"]),
        weights=str(values["model_weights_path"]),
    )


def _section(title: str, rows: list[tuple[str, object]]) -> Table:
    table = Table(title=title, box=None, show_header=False, padding=(0, 1))
    table.add_column(style="#555566", no_wrap=True)
    table.add_column(overflow="fold")
    for label, value in rows:
        table.add_row(label, str(value) if value not in (None, "") else "-")
    return table


def _overview(rows: list[tuple[str, object, str, object]]) -> Table:
    table = Table(title="Effective launch", box=None, show_header=False, padding=(0, 1))
    table.add_column(style="#555566", no_wrap=True)
    table.add_column(overflow="fold")
    table.add_column(style="#555566", no_wrap=True)
    table.add_column(overflow="fold")
    for left_label, left_value, right_label, right_value in rows:
        table.add_row(
            left_label,
            str(left_value) if left_value not in (None, "") else "-",
            right_label,
            str(right_value) if right_value not in (None, "") else "-",
        )
    return table


def build_model_details(model: dict[str, Any], config: MN5Config) -> Group:
    """Build the full selected-model configuration shown in the details pane."""
    effective = resolve_effective_model(model, config)
    values = effective.values
    heading = Text(str(model["model_name"]), style="bold")
    heading.append(
        "\n"
        f"{model.get('model_family', '-')} · "
        f"{model.get('model_variant', '-')} · "
        f"{model.get('model_type', '-')}",
        style="dim",
    )
    overview = _overview(
        [
            (
                "Nodes",
                values.get("num_nodes", 1),
                "GPUs / node",
                values.get("gpus_per_node", "-"),
            ),
            (
                "CPUs / task",
                values.get("cpus_per_task", "-"),
                "Time",
                values.get("time", "-"),
            ),
            (
                "Account",
                values.get("account", "-"),
                "QOS",
                values.get("qos", "-"),
            ),
            (
                "Partition",
                values.get("partition", "-"),
                "Reservation",
                values.get("reservation", "-"),
            ),
            (
                "Runtime",
                values.get("venv", "-"),
                "CUDA shim",
                values.get("cuda_compat_shim", "site default"),
            ),
        ],
    )
    paths = _section(
        "Paths",
        [
            ("Image", effective.image),
            ("Weights", effective.weights),
            ("Work dir", values.get("work_dir", "-")),
            ("Bind", values.get("bind", "-")),
        ],
    )
    env = model.get("env", {})
    engine_name = "SGLang arguments" if model.get("sglang_args") else "vLLM arguments"
    engine_args = model.get("sglang_args") or model.get("vllm_args") or {}
    env_table = _section("Environment", list(env.items()) or [("-", "none")])
    args_table = _section(
        engine_name,
        [
            (key, json.dumps(value) if isinstance(value, (dict, list)) else value)
            for key, value in engine_args.items()
        ]
        or [("-", "none")],
    )
    return Group(heading, Text(""), overview, paths, env_table, args_table)


def build_launch_status(
    phase: str,
    *,
    model_name: str | None = None,
    job_id: str | None = None,
    detail: str | None = None,
    local_port: int | None = None,
    config: MN5Config,
) -> Group:
    """Build the persistent, high-visibility launch state shown below the catalog."""
    heading = Text()
    heading.append(f"● {phase}", style=PHASE_STYLES.get(phase, ""))
    if model_name:
        heading.append(f"  {model_name}", style="bold")
    if job_id:
        heading.append(f"  ·  Job {job_id}", style="bold")

    lines: list[Text] = [heading]
    if detail:
        lines.append(Text(detail, style=""))
    if job_id and phase in {
        "SUBMITTED",
        "QUEUED",
        "STARTING",
        "READY",
        "OPENING TUNNEL",
    }:
        lines.append(
            Text(
                "Safe to quit — the Slurm job keeps running. Attach later: "
                f"uv run vec-inf-mn5 attach {job_id}",
                style="dim",
            )
        )
    elif job_id and phase == "FAILED":
        lines.append(
            Text(
                "Inspect the allocation and logs: "
                f"slurm-launcher job-show {job_id}; "
                f"slurm-launcher job-log {job_id} --stream stderr",
                style="dim",
            )
        )
    elif phase == "TUNNEL ACTIVE":
        endpoint_port = local_port or config.local_port
        lines.append(
            Text(
                "Safe to close the UI; the tunnel is detached. "
                f"Endpoint: http://127.0.0.1:{endpoint_port}/v1",
                style="bold",
            )
        )
    return Group(*lines)


def _phase_for_status(status: JobStatus) -> tuple[str, str]:
    """Translate remote lifecycle state into concise UI language."""
    if status.slurm_state == "PENDING":
        reason = f" ({status.reason})" if status.reason else ""
        return "QUEUED", f"Waiting for MN5 resources{reason}."
    if status.server_state == "READY":
        return "READY", f"Inference server is ready at {status.base_url}."
    return (
        "STARTING",
        f"Slurm: {status.slurm_state} · Server: {status.server_state}",
    )


class ConfirmLaunch(ModalScreen[LaunchMode | None]):
    """Confirm the selected model and choose tunnel behavior."""

    BINDINGS = [
        ("l", "launch_only", "Launch only"),
        ("escape", "cancel", "Cancel"),
    ]

    CSS = """
    #confirm-dialog {
        width: 72;
        height: auto;
        padding: 2 3;
        background: $surface;
    }

    #confirm-title {
        text-style: bold;
        margin-bottom: 1;
    }

    #confirm-summary {
        height: auto;
        margin-bottom: 1;
    }

    #confirm-actions {
        height: auto;
        align: center middle;
    }

    #confirm-actions Button {
        margin: 0 1;
    }
    """

    def __init__(self, model: dict[str, Any], config: MN5Config) -> None:
        super().__init__()
        self.model = model
        self.config = config

    def compose(self) -> ComposeResult:
        """Show a concise final resource summary and launch choices."""
        effective = resolve_effective_model(self.model, self.config)
        values = effective.values
        summary = (
            f"{values.get('num_nodes', 1)} node(s), "
            f"{values.get('gpus_per_node', '-')} GPU(s)/node, "
            f"{values.get('time', '-')}, account {values.get('account', '-')}\n"
            f"Image: {effective.image}"
        )
        yield Container(
            Static(f"Launch {self.model['model_name']}?", id="confirm-title"),
            Static(summary, id="confirm-summary"),
            Horizontal(
                Button(
                    "Launch + tunnel",
                    id="confirm-tunnel",
                    variant="success",
                ),
                Button("Launch only", id="confirm-only", variant="primary"),
                Button("Cancel", id="confirm-cancel", variant="error"),
                id="confirm-actions",
            ),
            id="confirm-dialog",
        )

    def on_mount(self) -> None:
        """Make Enter choose the common launch-and-tunnel path."""
        self.query_one("#confirm-tunnel", Button).focus()

    @on(Button.Pressed)
    def choose(self, event: Button.Pressed) -> None:
        """Return the selected launch mode to the model browser."""
        choices: dict[str, LaunchMode | None] = {
            "confirm-tunnel": "tunnel",
            "confirm-only": "only",
            "confirm-cancel": None,
        }
        self.dismiss(choices.get(str(event.button.id)))

    def action_launch_only(self) -> None:
        """Choose launch-only with the keyboard shortcut."""
        self.dismiss("only")

    def action_cancel(self) -> None:
        """Close the dialog without launching."""
        self.dismiss(None)


class MN5App(App[None]):
    """Browse resolved model profiles and launch the selected one quickly."""

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("/", "focus_filter", "Filter"),
        ("l", "confirm_launch", "Launch"),
        ("a", "attach_selected", "Attach"),
        ("c", "close_tunnel", "Close tunnel"),
        ("r", "reload_models", "Reload"),
    ]

    CSS = """
    Screen {
        layout: vertical;
    }

    #body {
        height: 1fr;
        margin: 0 1;
    }

    #catalog-pane {
        width: 48%;
        min-width: 54;
        max-width: 78;
        margin-right: 1;
        padding: 0 1;
        background: $boost;
        border-left: none;
    }

    #catalog-toolbar {
        height: 3;
        margin: 0;
    }

    #filter {
        width: 1fr;
        height: 3;
        margin: 0;
    }

    #launch-selected {
        width: 19;
        min-width: 19;
        height: 3;
        margin: 0 0 0 1;
    }

    #models {
        height: 1fr;
        margin: 0;
        scrollbar-size-vertical: 1;
    }

    #models DataTable {
        border: none;
    }

    DataTable:focus .datatable--cursor {
        background: $secondary 30%;
        color: $text;
    }

    DataTable .datatable--header {
        text-style: bold;
        padding: 0 1;
    }

    DataTable .datatable--row {
        padding: 0 1;
    }

    DataTable .datatable--row:hover {
        background: $secondary 15%;
    }

    #details-pane {
        width: 1fr;
        padding: 0 2;
        background: $surface;
    }

    #details {
        width: 1fr;
        height: auto;
    }

    #session-pane {
        height: 12;
        margin: 0 1;
        padding: 0 1;
        background: $boost;
        border-top: solid $primary 30%;
    }

    #session-header {
        height: 3;
        align-vertical: middle;
    }

    #session-title {
        width: 1fr;
        height: 3;
        content-align: left middle;
        text-style: bold;
    }

    #session-header Button {
        width: 16;
        height: 3;
        margin-left: 1;
    }

    #jobs {
        height: 1fr;
        scrollbar-size-vertical: 1;
    }

    #session-help {
        height: 2;
        color: $text-muted;
    }

    #launch-status {
        height: auto;
        min-height: 5;
        margin: 0 1;
        padding: 1 2;
        border-top: solid $primary 30%;
    }
    """

    def __init__(self, service: MN5Service) -> None:
        super().__init__()
        self.register_theme(
            Theme(
                name="vecinf-light",
                primary="#004578",
                secondary="#0178D4",
                accent="#ffa62b",
                warning="#ffa62b",
                error="#ba3c5b",
                success="#4EBF71",
                foreground="#1a1a1a",
                background="#f0f0f0",
                surface="#e8e8e8",
                panel="#e0e0e0",
                boost="#ececec",
                dark=False,
                variables={
                    "footer-key-foreground": "#0178D4",
                },
            )
        )
        self.theme = "vecinf-light"
        self.service = service
        self._all_models: list[dict[str, Any]] = []
        self._visible_models: list[dict[str, Any]] = []
        self._visible_jobs: list[JobRecord] = []
        self._tunnels_by_job: dict[str, TunnelStatus] = {}
        self._busy = False

    def compose(self) -> ComposeResult:
        """Build the searchable catalog and configuration details view."""
        yield Header()
        yield Horizontal(
            Vertical(
                Horizontal(
                    Input(placeholder="Filter models…", id="filter"),
                    Button(
                        "Launch…",
                        id="launch-selected",
                        variant="success",
                    ),
                    id="catalog-toolbar",
                ),
                DataTable(id="models", cursor_type="row"),
                id="catalog-pane",
            ),
            VerticalScroll(Static("Select a model.", id="details"), id="details-pane"),
            id="body",
        )
        yield Vertical(
            Horizontal(
                Static("Recent app launches", id="session-title"),
                Button(
                    "Attach", id="attach-selected", variant="primary", disabled=True
                ),
                Button("Close tunnel", id="close-tunnel", disabled=True),
                Button("Refresh", id="refresh-sessions"),
                id="session-header",
            ),
            DataTable(id="jobs", cursor_type="row"),
            Static(
                "Local launch history only; use slurm-launcher for cluster-wide jobs.",
                id="session-help",
            ),
            id="session-pane",
        )
        yield Static(
            "No launch in progress. Select a model and press Enter.",
            id="launch-status",
        )
        yield Footer()

    def on_mount(self) -> None:
        """Load model choices and locally tracked inference sessions."""
        models = self.query_one("#models", DataTable)
        models.add_columns("Model", "Profile")
        jobs = self.query_one("#jobs", DataTable)
        jobs.add_columns("Job", "Model", "Local connection")
        self._load_models(self.service.config.default_model)
        self._refresh_sessions()

    def _load_models(self, preferred: str | None = None) -> None:
        self._all_models = self.service.models()
        self._populate_models(self.query_one("#filter", Input).value, preferred)

    @staticmethod
    def _matches_model_query(model: dict[str, Any], query: str) -> bool:
        """Match model searches while ignoring spaces and punctuation."""
        needle = "".join(
            character for character in query.casefold() if character.isalnum()
        )
        haystack = "".join(
            character
            for character in (
                f"{model['model_name']} {model.get('model_family', '')}".casefold()
            )
            if character.isalnum()
        )
        return needle in haystack

    def _populate_models(self, query: str, preferred: str | None = None) -> None:
        table = self.query_one("#models", DataTable)
        normalized = query.strip()
        self._visible_models = [
            model
            for model in self._all_models
            if self._matches_model_query(model, normalized)
        ]
        table.clear(columns=False)
        selected_row = 0
        for index, model in enumerate(self._visible_models):
            name = str(model["model_name"])
            if name == preferred:
                selected_row = index
            table.add_row(
                name,
                f"{model.get('model_type', '-')} · "
                f"{model.get('num_nodes', 1)}×{model.get('gpus_per_node', '-')} GPU",
            )
        if self._visible_models:
            table.move_cursor(row=selected_row, column=0)
            table.focus()
            self._show_details(selected_row)
        else:
            self.query_one("#details", Static).update("No matching models.")

    def _selected_model(self) -> dict[str, Any] | None:
        index = self.query_one("#models", DataTable).cursor_coordinate.row
        if not self._visible_models or index >= len(self._visible_models):
            return None
        return self._visible_models[index]

    def _selected_job(self) -> JobRecord | None:
        index = self.query_one("#jobs", DataTable).cursor_coordinate.row
        if not self._visible_jobs or index >= len(self._visible_jobs):
            return None
        return self._visible_jobs[index]

    def _refresh_sessions(self) -> None:
        """Refresh local launch history and tunnel health off the UI thread."""
        self._refresh_sessions_worker()

    def _session_snapshot(self) -> tuple[list[JobRecord], list[TunnelStatus]]:
        """Read the small local session view rendered by the TUI."""
        return self.service.list_jobs()[:8], self.service.list_tunnels()

    @work(thread=True, group="sessions", exclusive=True, exit_on_error=False)
    def _refresh_sessions_worker(self) -> None:
        worker = get_current_worker()
        try:
            jobs, tunnels = self._session_snapshot()
        except Exception as exc:
            if not worker.is_cancelled:
                self.call_later(
                    self._show_session_error,
                    f"Could not inspect local sessions: {exc}",
                )
            return
        if not worker.is_cancelled:
            self.call_later(self._show_sessions, jobs, tunnels)

    def _show_sessions(
        self, jobs: list[JobRecord], tunnels: list[TunnelStatus]
    ) -> None:
        """Render local launches without duplicating cluster-wide job inspection."""
        selected = self._selected_job()
        selected_job_id = selected.job_id if selected else None
        self._visible_jobs = jobs
        self._tunnels_by_job = {tunnel.job_id: tunnel for tunnel in tunnels}
        table = self.query_one("#jobs", DataTable)
        table.clear(columns=False)
        selected_row = 0
        for index, job in enumerate(jobs):
            if job.job_id == selected_job_id:
                selected_row = index
            tunnel = self._tunnels_by_job.get(job.job_id)
            connection = (
                f"{tunnel.state.title()} · {tunnel.base_url}"
                if tunnel
                else "Not connected"
            )
            table.add_row(job.job_id, job.model_name, connection)
        if jobs:
            table.move_cursor(row=selected_row, column=0)
            self._show_session_help(selected_row)
        else:
            self.query_one("#session-help", Static).update(
                "No local launches yet. Use slurm-launcher jobs for cluster-wide jobs."
            )
        self._sync_action_buttons()

    def _show_session_error(self, detail: str) -> None:
        """Show a local session inspection error on the UI thread."""
        self.query_one("#session-help", Static).update(detail)

    def _show_session_help(self, index: int) -> None:
        if not 0 <= index < len(self._visible_jobs):
            return
        job = self._visible_jobs[index]
        tunnel = self._tunnels_by_job.get(job.job_id)
        if tunnel:
            health = "healthy" if tunnel.healthy else "not responding"
            detail = (
                f"Local API {tunnel.base_url} is {health}. "
                "Closing the tunnel never cancels the Slurm job."
            )
        else:
            detail = (
                f"Attach here when ready. Scheduler details: slurm-launcher "
                f"job-show {job.job_id} · logs: slurm-launcher job-log {job.job_id}"
            )
        self.query_one("#session-help", Static).update(detail)
        self._sync_action_buttons()

    def _sync_action_buttons(self) -> None:
        selected_job = self._selected_job()
        selected_has_tunnel = (
            selected_job is not None and selected_job.job_id in self._tunnels_by_job
        )
        self.query_one("#launch-selected", Button).disabled = self._busy
        self.query_one("#attach-selected", Button).disabled = (
            self._busy or not self._visible_jobs
        )
        self.query_one("#close-tunnel", Button).disabled = (
            self._busy or not selected_has_tunnel
        )
        self.query_one("#refresh-sessions", Button).disabled = self._busy

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._sync_action_buttons()

    def _finish_operation(
        self,
        jobs: list[JobRecord] | None,
        tunnels: list[TunnelStatus] | None,
        error: str | None,
    ) -> None:
        """Unlock the UI and render the snapshot read by the operation worker."""
        self._set_busy(False)
        if error is not None:
            self.query_one("#session-help", Static).update(error)
        elif jobs is not None and tunnels is not None:
            self._show_sessions(jobs, tunnels)

    def _complete_operation(self) -> None:
        """Finish an operation without starting a second background worker."""
        worker = get_current_worker()
        if worker.is_cancelled:
            return
        try:
            jobs, tunnels = self._session_snapshot()
        except Exception as exc:
            self.call_later(
                self._finish_operation,
                None,
                None,
                f"Could not inspect local sessions: {exc}",
            )
        else:
            self.call_later(self._finish_operation, jobs, tunnels, None)

    def _show_details(self, index: int) -> None:
        if 0 <= index < len(self._visible_models):
            self.query_one("#details", Static).update(
                build_model_details(self._visible_models[index], self.service.config)
            )

    def _set_launch_status(
        self,
        phase: str,
        *,
        model_name: str | None = None,
        job_id: str | None = None,
        detail: str | None = None,
        local_port: int | None = None,
    ) -> None:
        self.query_one("#launch-status", Static).update(
            build_launch_status(
                phase,
                model_name=model_name,
                job_id=job_id,
                detail=detail,
                local_port=local_port,
                config=self.service.config,
            )
        )

    @on(Input.Changed, "#filter")
    def filter_models(self, event: Input.Changed) -> None:
        """Filter model names and families as the user types."""
        self._populate_models(event.value)

    @on(DataTable.RowHighlighted, "#models")
    def highlight_model(self, event: DataTable.RowHighlighted) -> None:
        """Refresh details whenever the selected catalog row changes."""
        self._show_details(event.cursor_row)

    @on(DataTable.RowSelected, "#models")
    def select_model(self) -> None:
        """Open launch confirmation when Enter selects a catalog row."""
        self.action_confirm_launch()

    @on(Button.Pressed, "#launch-selected")
    def launch_button(self) -> None:
        """Open launch confirmation from the visible action button."""
        self.action_confirm_launch()

    @on(DataTable.RowHighlighted, "#jobs")
    def highlight_job(self, event: DataTable.RowHighlighted) -> None:
        """Show the selected launch's safest next actions."""
        self._show_session_help(event.cursor_row)

    @on(DataTable.RowSelected, "#jobs")
    def select_job(self) -> None:
        """Attach to the selected locally tracked launch."""
        self.action_attach_selected()

    @on(Button.Pressed, "#attach-selected")
    def attach_button(self) -> None:
        """Attach to the selected launch."""
        self.action_attach_selected()

    @on(Button.Pressed, "#close-tunnel")
    def close_tunnel_button(self) -> None:
        """Close the active local tunnel."""
        self.action_close_tunnel()

    @on(Button.Pressed, "#refresh-sessions")
    def refresh_sessions_button(self) -> None:
        """Refresh local job and tunnel state."""
        self._refresh_sessions()

    def action_focus_filter(self) -> None:
        """Focus and select the model filter."""
        filter_input = self.query_one("#filter", Input)
        filter_input.focus()
        filter_input.select_all()

    def action_reload_models(self) -> None:
        """Reload tracked catalog changes without restarting the TUI."""
        selected = self._selected_model()
        self._load_models(str(selected["model_name"]) if selected else None)
        self.notify(f"Loaded {len(self._all_models)} models.")

    def action_confirm_launch(self) -> None:
        """Show final resource confirmation for the selected model."""
        if self._busy:
            self.notify("Another local operation is in progress.", severity="warning")
            return
        model = self._selected_model()
        if model is None:
            self.notify("Select a model first.", severity="warning")
            return
        self.push_screen(
            ConfirmLaunch(model, self.service.config),
            lambda mode: self._confirmed(model, mode),
        )

    def _confirmed(self, model: dict[str, Any], mode: LaunchMode | None) -> None:
        if mode is None:
            return
        self._set_busy(True)
        self._launch_worker(str(model["model_name"]), mode == "tunnel")

    def action_attach_selected(self) -> None:
        """Wait for and attach to a locally tracked inference job."""
        if self._busy:
            self.notify("Another local operation is in progress.", severity="warning")
            return
        job = self._selected_job()
        if job is None:
            self.notify("Select a recent launch first.", severity="warning")
            return
        self._set_busy(True)
        self._attach_worker(job)

    def action_close_tunnel(self) -> None:
        """Close the selected job's local tunnel without changing Slurm."""
        if self._busy:
            self.notify("Another local operation is in progress.", severity="warning")
            return
        job = self._selected_job()
        tunnel = self._tunnels_by_job.get(job.job_id) if job else None
        if tunnel is None:
            self.notify("The selected launch has no managed tunnel.")
            return
        self._set_busy(True)
        self._close_tunnel_worker(tunnel)

    @work(thread=True, group="operation", exclusive=True, exit_on_error=False)
    def _attach_worker(self, job: JobRecord) -> None:
        """Wait for readiness, then make the selected job locally available."""
        worker = get_current_worker()

        def report_remote(status: JobStatus) -> None:
            if worker.is_cancelled:
                return
            phase, detail = _phase_for_status(status)
            self.call_later(
                self._set_launch_status,
                phase,
                model_name=job.model_name,
                job_id=job.job_id,
                detail=detail,
            )

        try:
            self.call_later(
                self._set_launch_status,
                "STARTING",
                model_name=job.model_name,
                job_id=job.job_id,
                detail="Checking server readiness before opening a local tunnel…",
            )
            status = self.service.wait(
                job.job_id,
                progress=report_remote,
                cancel_event=worker.cancelled_event,
            )
            self.call_later(
                self._set_launch_status,
                "OPENING TUNNEL",
                model_name=job.model_name,
                job_id=job.job_id,
                detail="The server is ready; opening the local SSH tunnel…",
            )
            attachment = self.service.attach(job.job_id, background=True)
            self.call_later(
                self._set_launch_status,
                "TUNNEL ACTIVE",
                model_name=job.model_name,
                job_id=job.job_id,
                detail=(
                    f"Local port {attachment.local_port} · tunnel PID "
                    f"{attachment.pid} · remote {status.base_url}"
                ),
                local_port=attachment.local_port,
            )
        except WaitCancelledError:
            return
        except Exception as exc:
            if not worker.is_cancelled:
                self.call_later(
                    self._set_launch_status,
                    "FAILED",
                    model_name=job.model_name,
                    job_id=job.job_id,
                    detail=str(exc),
                )
        finally:
            self._complete_operation()

    @work(thread=True, group="operation", exclusive=True, exit_on_error=False)
    def _close_tunnel_worker(self, tunnel: TunnelStatus) -> None:
        """Close the active managed tunnel without touching the remote job."""
        worker = get_current_worker()
        try:
            closed = self.service.close_tunnel(tunnel.job_id)
            detail = (
                "Local tunnel closed. The Slurm job was not cancelled."
                if closed
                else "The tunnel was already closed. The Slurm job was not changed."
            )
            self.call_later(
                self._set_launch_status,
                "TUNNEL CLOSED",
                model_name=tunnel.model_name,
                job_id=tunnel.job_id,
                detail=detail,
            )
        except Exception as exc:
            if not worker.is_cancelled:
                self.call_later(
                    self._set_launch_status,
                    "TUNNEL ERROR",
                    model_name=tunnel.model_name,
                    job_id=tunnel.job_id,
                    detail=str(exc),
                )
        finally:
            self._complete_operation()

    @work(thread=True, group="operation", exclusive=True, exit_on_error=False)
    def _launch_worker(self, model_name: str, open_tunnel: bool) -> None:
        """Synchronize if needed, submit, and optionally attach a tunnel."""
        worker = get_current_worker()
        job_id: str | None = None

        def report_preparation(message: str) -> None:
            if not worker.is_cancelled:
                self.call_later(
                    self._set_launch_status,
                    "PREPARING",
                    model_name=model_name,
                    detail=message,
                )

        def report_remote(status: JobStatus) -> None:
            if worker.is_cancelled:
                return
            phase, detail = _phase_for_status(status)
            self.call_later(
                self._set_launch_status,
                phase,
                model_name=model_name,
                job_id=status.job_id,
                detail=detail,
            )

        try:
            report_preparation("Checking the remote checkout and submitting to Slurm…")
            record = self.service.launch(model_name, progress=report_preparation)
            job_id = record.job_id
            self.call_later(
                self._set_launch_status,
                "SUBMITTED",
                model_name=model_name,
                job_id=job_id,
                detail="The Slurm job has been accepted.",
            )
            if not open_tunnel:
                return
            status = self.service.wait(
                job_id,
                progress=report_remote,
                cancel_event=worker.cancelled_event,
            )
            self.call_later(
                self._set_launch_status,
                "OPENING TUNNEL",
                model_name=model_name,
                job_id=job_id,
                detail="The server is ready; opening the local SSH tunnel…",
            )
            attachment = self.service.attach(job_id, background=True)
            self.call_later(
                self._set_launch_status,
                "TUNNEL ACTIVE",
                model_name=model_name,
                job_id=job_id,
                detail=(
                    f"Local port {attachment.local_port} · tunnel PID "
                    f"{attachment.pid} · remote {status.base_url}"
                ),
                local_port=attachment.local_port,
            )
        except WaitCancelledError:
            return
        except Exception as exc:
            if not worker.is_cancelled:
                self.call_later(
                    self._set_launch_status,
                    "FAILED",
                    model_name=model_name,
                    job_id=job_id,
                    detail=str(exc),
                )
        finally:
            self._complete_operation()


def run_ui(service: MN5Service) -> None:
    """Run the interactive model browser and launcher."""
    MN5App(service).run()
