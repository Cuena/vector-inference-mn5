"""Interactive model browser and launcher for the MN5 inference workflow."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

import yaml  # type: ignore[import-untyped]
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

from vec_inf.mn5.config import ENVIRONMENT_CONFIG_PATH, MN5Config
from vec_inf.mn5.jobs import JobStatus, WaitCancelledError
from vec_inf.mn5.service import MN5Service


LaunchMode = Literal["tunnel", "only"]


PHASE_STYLES = {
    "PREPARING": "#996600",
    "SUBMITTED": "#005588",
    "QUEUED": "#996600",
    "STARTING": "#996600",
    "READY": "#1a7a3a",
    "OPENING TUNNEL": "#005588",
    "TUNNEL ACTIVE": "#1a7a3a",
    "FAILED": "#b32d2d",
}


@dataclass(frozen=True)
class EffectiveModel:
    """Catalog entry combined with site and user defaults for display."""

    raw: dict[str, Any]
    values: dict[str, Any]
    image: str
    weights: str


def resolve_effective_model(model: dict[str, Any], config: MN5Config) -> EffectiveModel:
    """Resolve the configuration values that the remote launcher will receive."""
    environment = (
        yaml.safe_load(ENVIRONMENT_CONFIG_PATH.read_text(encoding="utf-8")) or {}
    )
    defaults = dict(environment.get("default_args", {}))
    paths = environment.get("paths", {})
    values = {**defaults, **model}
    values["account"] = config.account
    values["work_dir"] = config.work_dir
    image = str(
        model.get("image_path")
        or paths.get("vllm_image_path")
        or paths.get("image_path")
        or "-"
    )
    weights_parent = str(defaults.get("model_weights_parent_dir", ""))
    weights_name = str(
        model.get("model_weights_dir_name") or model.get("model_name", "")
    )
    weights = f"{weights_parent.rstrip('/')}/{weights_name}" if weights_parent else "-"
    return EffectiveModel(raw=model, values=values, image=image, weights=weights)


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
        self._launching = False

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
        yield Static(
            "No launch in progress. Select a model and press Enter.",
            id="launch-status",
        )
        yield Footer()

    def on_mount(self) -> None:
        """Load the catalog and select the configured default model."""
        table = self.query_one("#models", DataTable)
        table.add_columns("Model", "Profile")
        self._load_models(self.service.config.default_model)

    def _load_models(self, preferred: str | None = None) -> None:
        self._all_models = self.service.models()
        self._populate_models(self.query_one("#filter", Input).value, preferred)

    def _populate_models(self, query: str, preferred: str | None = None) -> None:
        table = self.query_one("#models", DataTable)
        normalized = query.strip().casefold()
        self._visible_models = [
            model
            for model in self._all_models
            if normalized in str(model["model_name"]).casefold()
            or normalized in str(model.get("model_family", "")).casefold()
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
        if self._launching:
            self.notify("A launch is already in progress.", severity="warning")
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
        self._launching = True
        self.query_one("#launch-selected", Button).disabled = True
        self._launch_worker(str(model["model_name"]), mode == "tunnel")

    def _finish_launch(self) -> None:
        self._launching = False
        self.query_one("#launch-selected", Button).disabled = False

    @work(thread=True, group="launch", exit_on_error=False)
    def _launch_worker(self, model_name: str, open_tunnel: bool) -> None:
        """Synchronize if needed, submit, and optionally attach a tunnel."""
        worker = get_current_worker()
        job_id: str | None = None

        def report_preparation(message: str) -> None:
            if not worker.is_cancelled:
                self.call_from_thread(
                    self._set_launch_status,
                    "PREPARING",
                    model_name=model_name,
                    detail=message,
                )

        def report_remote(status: JobStatus) -> None:
            if worker.is_cancelled:
                return
            phase, detail = _phase_for_status(status)
            self.call_from_thread(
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
            self.call_from_thread(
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
            self.call_from_thread(
                self._set_launch_status,
                "OPENING TUNNEL",
                model_name=model_name,
                job_id=job_id,
                detail="The server is ready; opening the local SSH tunnel…",
            )
            attachment = self.service.attach(job_id, background=True)
            self.call_from_thread(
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
                self.call_from_thread(
                    self._set_launch_status,
                    "FAILED",
                    model_name=model_name,
                    job_id=job_id,
                    detail=str(exc),
                )
        finally:
            if not worker.is_cancelled:
                self.call_from_thread(self._finish_launch)


def run_ui(service: MN5Service) -> None:
    """Run the interactive model browser and launcher."""
    MN5App(service).run()
