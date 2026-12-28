"""Interactive model browser and launcher for the MN5 inference workflow."""

from __future__ import annotations

import json
from dataclasses import dataclass
from threading import Event
from typing import Any, Literal

from rich.console import Group
from rich.table import Table
from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.events import Resize
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import (
    Button,
    Collapsible,
    DataTable,
    Footer,
    Header,
    Input,
    Static,
    TabbedContent,
    TabPane,
)
from textual.worker import get_current_worker

from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.jobs import JobStatus, WaitCancelledError
from vec_inf.mn5.service import MN5Service, SessionRefreshError, resolve_model_profile
from vec_inf.mn5.state import JobRecord
from vec_inf.mn5.tunnel import TunnelStatus


LaunchMode = Literal["tunnel", "only"]


PHASE_STYLES = {
    "PREPARING": "bold",
    "SUBMITTED": "bold",
    "QUEUED": "bold",
    "STARTING": "bold",
    "READY": "bold",
    "OPENING TUNNEL": "bold",
    "TUNNEL ACTIVE": "bold",
    "TUNNEL CLOSED": "",
    "TUNNEL ERROR": "bold red",
    "FAILED": "bold red",
    "WAIT STOPPED": "bold",
    "STATUS UNAVAILABLE": "bold",
    "JOB INACTIVE": "bold",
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


def _outline(text: str) -> str:
    """Render a compact one-line outline affordance for secondary buttons."""
    return f"\\[{text}]"


def _int_value(value: object, default: int) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            pass
    return default


def _engine_arguments(entry: dict[str, Any]) -> dict[str, Any]:
    """Return engine arguments from raw or resolved model configuration."""
    for key in ("engine_args", "sglang_args", "vllm_args"):
        args = entry.get(key)
        if isinstance(args, dict) and args:
            return args
    return {}


def _int_argument(args: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        raw = args.get(key)
        if isinstance(raw, bool) or raw is None:
            continue
        try:
            return int(raw)
        except (TypeError, ValueError):
            continue
    return None


def _context_length(entry: dict[str, Any]) -> int | None:
    return _int_argument(
        _engine_arguments(entry), "--max-model-len", "--context-length"
    )


def _max_sequences(entry: dict[str, Any]) -> int | None:
    return _int_argument(
        _engine_arguments(entry), "--max-num-seqs", "--max-running-requests"
    )


def _compact_context(tokens: int) -> str:
    if tokens >= 1000:
        return f"{tokens // 1000}K ctx"
    return f"{tokens} ctx"


def _model_metadata(model: dict[str, Any]) -> str:
    """Summarize model type, GPU footprint, and configured context compactly."""
    nodes = _int_value(model.get("num_nodes", 1), 1)
    gpus_per_node = _int_value(model.get("gpus_per_node", 1), 1)
    total_gpus = nodes * gpus_per_node
    gpu_label = f"{total_gpus} GPU" if total_gpus == 1 else f"{total_gpus} GPUs"
    if nodes > 1:
        gpu_label += f" ({nodes}×{gpus_per_node})"
    parts = [str(model.get("model_type", "-")), gpu_label]
    context = _context_length(model)
    if context is not None:
        parts.append(_compact_context(context))
    return " · ".join(parts)


def _section(
    title: str,
    rows: list[tuple[str, object]],
    *,
    count: int | None = None,
) -> Table:
    display_title = f"{title} ({count})" if count is not None else title
    table = Table(
        title=display_title,
        title_justify="left",
        title_style="bold",
        box=None,
        show_header=False,
        padding=(0, 1),
        pad_edge=False,
    )
    table.add_column(no_wrap=True)
    table.add_column(overflow="fold")
    for label, value in rows:
        table.add_row(label, str(value) if value not in (None, "") else "-")
    return table


def _overview(rows: list[tuple[str, object]]) -> Table:
    return _section("Effective launch", rows)


def _model_detail_sections(
    model: dict[str, Any], config: MN5Config
) -> tuple[Group, dict[str, Table]]:
    """Separate the resource summary from the optional configuration sections."""
    effective = resolve_effective_model(model, config)
    values = effective.values
    heading = Text()
    heading.append(str(model["model_name"]), style="bold")
    heading.append(
        "\n"
        f"{model.get('model_family', '-')} · "
        f"{model.get('model_variant', '-')} · "
        f"{model.get('model_type', '-')}",
        style="",
    )
    nodes = _int_value(values.get("num_nodes", model.get("num_nodes", 1)), 1)
    gpus_per_node = _int_value(
        values.get("gpus_per_node", model.get("gpus_per_node", 1)), 1
    )
    overview_rows: list[tuple[str, object]] = [
        ("GPUs", f"{nodes * gpus_per_node} ({nodes} × {gpus_per_node})"),
    ]
    context = _context_length(values)
    if context is not None:
        overview_rows.append(("Context", f"{context:,}"))
    max_sequences = _max_sequences(values)
    if max_sequences is not None:
        overview_rows.append(("Max seqs", max_sequences))
    overview_rows.extend(
        [
            ("CPUs / task", values.get("cpus_per_task", "-")),
            ("Time", values.get("time", "-")),
            ("Account", values.get("account", "-")),
            ("QOS", values.get("qos", "-")),
            ("Partition", values.get("partition", "-")),
            ("Runtime", values.get("venv", "-")),
            ("Engine", values.get("engine", "-")),
            ("Image", effective.image.rsplit("/", 1)[-1]),
        ]
    )
    overview = _overview(overview_rows)
    path_rows = [
        ("Image", effective.image),
        ("Weights", effective.weights),
        ("Work dir", values.get("work_dir", "-")),
        ("Bind", values.get("bind", "-")),
    ]
    paths = _section("Paths", path_rows, count=len(path_rows))
    env = model.get("env", {})
    env_rows = list(env.items())
    engine_name = "SGLang arguments" if model.get("sglang_args") else "vLLM arguments"
    engine_args = model.get("sglang_args") or model.get("vllm_args") or {}
    arg_rows = [
        (key, json.dumps(value) if isinstance(value, (dict, list)) else value)
        for key, value in engine_args.items()
    ]
    env_table = _section(
        "Environment", env_rows or [("-", "none")], count=len(env_rows)
    )
    args_table = _section(engine_name, arg_rows or [("-", "none")], count=len(arg_rows))
    return Group(heading, Text(""), overview), {
        "Paths": paths,
        "Environment": env_table,
        engine_name: args_table,
    }


def build_model_details(model: dict[str, Any], config: MN5Config) -> Group:
    """Build the complete configuration for plain-text rendering."""
    summary, sections = _model_detail_sections(model, config)
    return Group(summary, *sections.values())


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
    heading.append(phase, style=PHASE_STYLES.get(phase, ""))
    if model_name:
        heading.append(f"  {model_name}", style="bold")
    if job_id:
        heading.append(f"  ·  Job {job_id}", style="bold")

    lines: list[Text] = [heading]
    if detail and phase != "TUNNEL ACTIVE":
        lines.append(Text(detail, style=""))
    if job_id and phase in {
        "SUBMITTED",
        "QUEUED",
        "STARTING",
        "READY",
        "OPENING TUNNEL",
        "WAIT STOPPED",
    }:
        lines.append(
            Text(
                "Safe to quit — the Slurm job keeps running. Attach later: "
                f"uv run vec-inf-mn5 attach {job_id}",
                style="",
            )
        )
    elif job_id and phase == "TUNNEL ERROR":
        lines.append(
            Text(
                f"Retry: uv run vec-inf-mn5 attach {job_id} · "
                f"Inspect job: slurm-launcher job-show {job_id}",
                style="",
            )
        )
    elif job_id and phase == "FAILED":
        lines.append(
            Text(
                "Inspect the allocation and logs: "
                f"slurm-launcher job-show {job_id}; "
                f"slurm-launcher job-log {job_id} --stream stderr",
                style="",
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
        width: 80;
        max-width: 94%;
        max-height: 90%;
        height: 16;
        padding: 1 2;
        background: $surface;
        border: solid $foreground;
    }

    #confirm-title {
        height: auto;
        text-style: bold;
        margin-bottom: 1;
    }

    #confirm-summary-scroll {
        height: 1fr;
        margin-bottom: 1;
    }

    #confirm-summary {
        height: auto;
    }

    #confirm-actions {
        height: auto;
        align: left middle;
    }

    #confirm-actions Button {
        width: auto;
        min-width: 0;
        margin: 0 2 0 0;
    }

    ConfirmLaunch.narrow #confirm-actions {
        layout: vertical;
    }

    ConfirmLaunch.narrow #confirm-actions Button {
        width: 1fr;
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
            f"Image: {effective.image}\n\n"
            "Launch + tunnel waits for the server, then opens a local API URL.\n"
            "Launch only submits the job; connect later from Sessions & tunnels."
        )
        yield Container(
            Static(
                f"Launch {self.model['model_name']}?",
                id="confirm-title",
                markup=False,
            ),
            VerticalScroll(
                Static(summary, id="confirm-summary", markup=False),
                id="confirm-summary-scroll",
            ),
            Horizontal(
                Button(
                    "Launch + tunnel",
                    id="confirm-tunnel",
                ),
                Button(_outline("Launch only"), id="confirm-only"),
                Button(_outline("Cancel"), id="confirm-cancel"),
                id="confirm-actions",
            ),
            id="confirm-dialog",
        )

    def on_mount(self) -> None:
        """Make Enter choose the common launch-and-tunnel path."""
        self.set_class(self.size.width < 70, "narrow")
        self.query_one("#confirm-tunnel", Button).focus()

    def on_resize(self, event: Resize) -> None:
        """Stack launch choices when the terminal cannot fit them side by side."""
        self.set_class(event.size.width < 70, "narrow")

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


class ModelConfiguration(Vertical):
    """Show resources first and reveal lengthy configuration only on request."""

    def __init__(
        self,
        model: dict[str, Any] | None = None,
        config: MN5Config | None = None,
        *,
        widget_id: str | None = None,
    ) -> None:
        super().__init__(id=widget_id)
        self._initial_model = model
        self._config = config
        self._model_name: str | None = None

    def compose(self) -> ComposeResult:
        """Keep the summary visible above three independent disclosure controls."""
        yield Static("Select a model.", classes="detail-summary", markup=False)
        for title in ("Paths", "Environment", "Engine arguments"):
            yield Collapsible(
                Static(classes="detail-section"),
                title=title,
                collapsed=True,
                collapsed_symbol="+",
                expanded_symbol="−",
            )

    def on_mount(self) -> None:
        """Populate a dialog's initial model after its children are mounted."""
        if self._initial_model is not None and self._config is not None:
            self.show_model(self._initial_model, self._config)
        elif self._model_name is None:
            self.show_empty("Select a model.")

    def show_model(self, model: dict[str, Any], config: MN5Config) -> None:
        """Update every section and collapse advanced details for a new model."""
        summary, sections = _model_detail_sections(model, config)
        changed = self._model_name != model["model_name"]
        self._model_name = str(model["model_name"])
        self.query_one(".detail-summary", Static).update(summary)
        for disclosure, (title, table) in zip(
            self.query(Collapsible), sections.items()
        ):
            disclosure.display = True
            disclosure.title = str(table.title) if table.title is not None else title
            table.title = None
            disclosure.query_one(".detail-section", Static).update(table)
            if changed:
                disclosure.collapsed = True

    def show_empty(self, message: str) -> None:
        """Clear configuration left by a model that no longer matches the search."""
        self._model_name = None
        self.query_one(".detail-summary", Static).update(message)
        for disclosure in self.query(Collapsible):
            disclosure.display = False
            disclosure.collapsed = True


class DetailsScroll(VerticalScroll):
    """Scrollable model details that do not interrupt keyboard navigation."""

    can_focus = False


class ModelDetails(ModalScreen[None]):
    """Expose the complete configuration without crowding a narrow catalog."""

    BINDINGS = [("escape", "close", "Close")]

    def __init__(self, model: dict[str, Any], config: MN5Config) -> None:
        super().__init__()
        self.model = model
        self.config = config

    def compose(self) -> ComposeResult:
        """Keep long configurations scrollable above the close action."""
        with Vertical(id="model-dialog"):
            with VerticalScroll():
                yield ModelConfiguration(self.model, self.config)
            yield Button(_outline("Back to models"), id="close-details")

    @on(Button.Pressed, "#close-details")
    def action_close(self) -> None:
        """Return to the selected model."""
        self.dismiss(None)


class MN5App(App[None]):
    """Browse resolved model profiles and launch the selected one quickly."""

    TITLE = "MN5 Inference"

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("/", "focus_filter", "Search"),
        Binding("l", "confirm_launch", "Launch"),
        Binding("i", "model_details", "Details"),
        Binding("t", "focus_sessions", "Sessions"),
        Binding("m", "focus_models", "Models"),
        Binding("r", "refresh_sessions", "Refresh"),
        Binding("c", "copy_endpoint", "Copy URL"),
        Binding("d", "close_tunnel", "Disconnect"),
        Binding("o", "attach_selected", "Open"),
        Binding("1", "focus_models", "Models", show=False),
        Binding("2", "focus_sessions", "Sessions", show=False),
        Binding("j", "cursor_down", "Down", show=False),
        Binding("k", "cursor_up", "Up", show=False),
    ]

    CSS_PATH = "ui.tcss"

    def __init__(self, service: MN5Service) -> None:
        super().__init__(ansi_color=True)
        # ANSI defaults preserve the terminal’s own foreground and background.
        self.theme = "ansi-light"
        self.service = service
        self._all_models: list[dict[str, Any]] = []
        self._visible_models: list[dict[str, Any]] = []
        self._visible_jobs: list[JobRecord] = []
        self._tunnels_by_job: dict[str, TunnelStatus] = {}
        self._busy = False
        self._waiting_event: Event | None = None
        self._operation_job_id: str | None = None
        self._operation_phase: str | None = None
        self._closed_banner_timer: Timer | None = None
        self._session_revision = 0
        self._refreshing = False
        self._session_error: str | None = None

    def compose(self) -> ComposeResult:
        """Build the searchable catalog and configuration details view."""
        yield Header()
        with TabbedContent(initial="models-tab"):
            with TabPane("Models", id="models-tab"):
                yield Horizontal(
                    Vertical(
                        Static("Model catalog", classes="pane-title"),
                        Input(placeholder="Search models…  (press /)", id="filter"),
                        DataTable(id="models", cursor_type="row", show_header=False),
                        Horizontal(
                            Button(_outline("Details"), id="model-details"),
                            Button(
                                "Launch model…",
                                id="launch-selected",
                            ),
                            id="catalog-actions",
                        ),
                        id="catalog-pane",
                    ),
                    DetailsScroll(
                        ModelConfiguration(widget_id="details"), id="details-pane"
                    ),
                    id="body",
                )
            with TabPane("Sessions & tunnels", id="sessions-tab"):
                yield Vertical(
                    Static("Sessions · checking connections…", id="session-title"),
                    Horizontal(
                        Vertical(
                            DataTable(id="jobs", cursor_type="row"),
                            Static("", id="session-empty", markup=False),
                            Button(_outline("Refresh sessions"), id="refresh-sessions"),
                            id="session-list",
                        ),
                        VerticalScroll(
                            Static(
                                "Select a session to manage its local tunnel.",
                                id="connection-summary",
                            ),
                            Horizontal(
                                Button(
                                    "Open tunnel",
                                    id="tunnel-action",
                                    disabled=True,
                                ),
                                Button(
                                    _outline("Copy endpoint"),
                                    id="copy-endpoint",
                                    disabled=True,
                                ),
                                Button(
                                    _outline("Disconnect"),
                                    id="disconnect-tunnel",
                                    disabled=True,
                                ),
                                id="connection-actions",
                            ),
                            Static(
                                "A tunnel makes an MN5 server available on this computer. "
                                "Closing it keeps the Slurm job running.",
                                id="session-help",
                                markup=False,
                            ),
                            id="session-actions",
                        ),
                        id="session-main",
                    ),
                    id="session-pane",
                )
        with Horizontal(id="operation-bar"):
            with VerticalScroll(id="status-scroll"):
                yield Static(
                    "No launch in progress. Enter to launch · t for tunnels",
                    id="launch-status",
                    markup=False,
                )
            yield Button(_outline("Stop waiting"), id="stop-waiting")
        yield Footer()

    def on_mount(self) -> None:
        """Load model choices and locally tracked inference sessions."""
        models = self.query_one("#models", DataTable)
        models.add_column("Model", key="model")
        jobs = self.query_one("#jobs", DataTable)
        jobs.add_column("Job / model", key="session")
        jobs.add_column("Local tunnel", width=18, key="connection")
        self._adapt_layout(self.size.width, self.size.height)
        self._load_models(self.service.config.default_model)
        self._refresh_sessions()
        self.set_interval(15, self._poll_sessions)

    def on_resize(self, event: Resize) -> None:
        """Adapt panes and table widths when the terminal changes size."""
        self._adapt_layout(event.size.width, event.size.height)

    def _adapt_layout(self, width: int, height: int) -> None:
        self.screen_stack[0].set_class(width < 110, "compact")
        self.screen_stack[0].set_class(height < 32, "short")
        self.screen_stack[0].set_class(height < 24, "tiny")
        self.call_after_refresh(self._fit_tables)

    @on(TabbedContent.TabActivated)
    def tab_activated(self) -> None:
        """Fit columns once the newly visible pane has its actual width."""
        self.call_after_refresh(self._fit_tables)
        self.refresh_bindings()
        self._clear_closed_banner()
        self._poll_sessions()

    def _poll_sessions(self) -> None:
        """Keep visible sessions current without overlapping a local operation."""
        if (
            self.query_one(TabbedContent).active == "sessions-tab"
            and not self._busy
            and not self._refreshing
        ):
            self._refresh_sessions()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Show keyboard actions that apply to the current workspace."""
        tabs = self.query(TabbedContent)
        if not tabs:
            return True
        models_active = tabs.first(TabbedContent).active == "models-tab"
        filter_inputs = self.query("#filter")
        if (
            filter_inputs
            and filter_inputs.first(Input).has_focus
            and action
            in {
                "quit",
                "focus_filter",
                "confirm_launch",
                "model_details",
                "focus_sessions",
                "focus_models",
                "refresh_sessions",
                "copy_endpoint",
                "close_tunnel",
                "attach_selected",
                "cursor_down",
                "cursor_up",
            }
        ):
            return False
        if action in {"confirm_launch", "model_details", "focus_sessions"}:
            return models_active
        if action in {
            "focus_models",
            "refresh_sessions",
            "copy_endpoint",
            "close_tunnel",
            "attach_selected",
        }:
            return not models_active
        if action in {"cursor_down", "cursor_up"}:
            focused = self.focused
            expected = "models" if models_active else "jobs"
            return isinstance(focused, DataTable) and focused.id == expected
        return True

    def on_key(self, event: events.Key) -> None:
        """Move from the search field to the catalog and clear with Escape."""
        filter_input = self.query_one("#filter", Input)
        if not filter_input.has_focus:
            return
        if event.key == "down":
            event.prevent_default()
            event.stop()
            self.query_one("#models", DataTable).focus()
        elif event.key == "escape":
            event.prevent_default()
            event.stop()
            if filter_input.value:
                filter_input.value = ""
            self.query_one("#models", DataTable).focus()

    def _fit_tables(self) -> None:
        """Constrain long names to their pane instead of scrolling actions away."""
        for selector, key, reserved in (
            ("#models", "model", 5),
            ("#jobs", "session", 25),
        ):
            table = self.query_one(selector, DataTable)
            if table.size.width < 10:
                continue
            for column in table.columns.values():
                if column.key.value == key:
                    column.auto_width = False
                    column.width = max(8, table.size.width - reserved)
            table.refresh(layout=True)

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
            label = Text(overflow="ellipsis", no_wrap=True)
            label.append(name, style="bold")
            label.append(f"\n{_model_metadata(model)}", style="dim")
            table.add_row(label, height=2)
        self.query_one("#launch-selected", Button).disabled = (
            self._busy or not self._visible_models
        )
        self.query_one("#model-details", Button).disabled = not self._visible_models
        if self._visible_models:
            table.move_cursor(row=selected_row, column=0)
            if not self.query_one("#filter", Input).has_focus:
                table.focus()
            self._show_details(selected_row)
        else:
            self.query_one("#details", ModelConfiguration).show_empty(
                "No matching models."
            )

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
        self._session_revision += 1
        self._refreshing = True
        self.query_one("#session-title", Static).update(
            "Checking MN5 sessions and local tunnels…"
        )
        self._sync_action_buttons()
        self._refresh_sessions_worker(self._session_revision)

    def _session_snapshot(self) -> tuple[list[JobRecord], list[TunnelStatus]]:
        """Read active jobs and local tunnels rendered by the TUI."""
        return self.service.list_sessions(limit=None)

    @work(thread=True, group="sessions", exclusive=True, exit_on_error=False)
    def _refresh_sessions_worker(self, revision: int) -> None:
        worker = get_current_worker()
        try:
            jobs, tunnels = self._session_snapshot()
        except SessionRefreshError as exc:
            if not worker.is_cancelled:
                self.call_later(
                    self._apply_session_refresh,
                    revision,
                    exc.jobs,
                    exc.tunnels,
                    f"Could not inspect sessions: {exc}",
                )
            return
        except Exception as exc:
            if not worker.is_cancelled:
                self.call_later(
                    self._apply_session_refresh,
                    revision,
                    None,
                    None,
                    f"Could not inspect local sessions: {exc}",
                )
            return
        if not worker.is_cancelled:
            self.call_later(self._apply_session_refresh, revision, jobs, tunnels, None)

    def _apply_session_refresh(
        self,
        revision: int,
        jobs: list[JobRecord] | None,
        tunnels: list[TunnelStatus] | None,
        error: str | None,
    ) -> None:
        """Ignore health snapshots taken before a connection operation began."""
        if revision != self._session_revision:
            return
        self._refreshing = False
        if error:
            self._show_session_error(error, jobs, tunnels)
        elif jobs is not None and tunnels is not None:
            self._show_sessions(jobs, tunnels)
        self._sync_action_buttons()

    def _show_sessions(
        self,
        jobs: list[JobRecord],
        tunnels: list[TunnelStatus],
        *,
        error: str | None = None,
    ) -> None:
        """Render local launches without duplicating cluster-wide job inspection."""
        selected = self._selected_job()
        selected_job_id = selected.job_id if selected else None
        self._session_error = error
        self._visible_jobs = jobs
        self._tunnels_by_job = {tunnel.job_id: tunnel for tunnel in tunnels}
        table = self.query_one("#jobs", DataTable)
        table.clear(columns=False)
        selected_row = 0
        for index, job in enumerate(jobs):
            if job.job_id == selected_job_id:
                selected_row = index
            tunnel = self._tunnels_by_job.get(job.job_id)
            if error:
                connection = Text("○ Unverified", style="bold")
            elif tunnel and tunnel.job_active is False:
                connection = Text("○ Job inactive", style="dim")
            elif tunnel:
                connection = Text(
                    "● Connected" if tunnel.healthy else "● Not responding",
                    style="bold green" if tunnel.healthy else "bold red",
                )
            else:
                connection = Text("○ No local tunnel", style="dim")
            progress = self._connection_progress(job.job_id)
            if progress and not error:
                connection = Text(f"◌ {progress}", style="bold")
            label = Text(overflow="ellipsis", no_wrap=True)
            label.append(job.model_name, style="bold")
            label.append(f"\nJob {job.job_id}", style="dim")
            table.add_row(label, connection, key=job.job_id, height=2)
        healthy = sum(
            tunnel.healthy and tunnel.job_active is not False for tunnel in tunnels
        )
        inactive = sum(tunnel.job_active is False for tunnel in tunnels)
        session_word = "session" if len(jobs) == 1 else "sessions"
        self.query_one("#session-title", Static).update(
            "Session status unavailable · r to retry"
            if error
            else f"{len(jobs)} {session_word} · {healthy} connected · "
            f"{len(tunnels) - healthy - inactive} not responding"
            + (f" · {inactive} job inactive" if inactive else "")
        )
        self.query_one("#session-empty").display = not jobs
        self.query_one("#jobs").display = bool(jobs)
        self.query_one("#session-empty", Static).update(
            "No verified sessions.\nRefresh to check MN5 again."
            if error
            else "No active sessions.\nLaunch a model from Models to get started."
        )
        if jobs:
            table.move_cursor(row=selected_row, column=0)
            self._show_session_help(selected_row)
        else:
            self.query_one("#connection-summary", Static).update(
                "Session status unavailable.\nRefresh to check MN5 again."
                if error
                else "No recent sessions.\nLaunch a model to get started."
            )
            self.query_one("#session-help", Static).update(
                error
                or "No active sessions. Past launches remain available with: "
                "vec-inf-mn5 recent"
            )
        self._sync_action_buttons()

        self._reconcile_connection_status()

    def _reconcile_connection_status(self) -> None:
        """Keep a completed connection banner consistent with refreshed evidence."""
        if self._busy or self._operation_phase not in {
            "TUNNEL ACTIVE",
            "STATUS UNAVAILABLE",
            "JOB INACTIVE",
        }:
            return
        job_id = self._operation_job_id
        if job_id is None:
            return
        tunnel = self._tunnels_by_job.get(job_id)
        if self._session_error:
            phase, detail = (
                "STATUS UNAVAILABLE",
                "Refresh failed; connection status is unverified.",
            )
        elif tunnel is None:
            phase, detail = (
                "TUNNEL CLOSED",
                "No managed local tunnel remains for this job.",
            )
        elif tunnel.job_active is False:
            phase, detail = (
                "JOB INACTIVE",
                "The job is no longer active in Slurm. Disconnect cleans up its leftover tunnel.",
            )
        elif not tunnel.healthy:
            phase, detail = "TUNNEL ERROR", "The local API is no longer responding."
        else:
            phase, detail = "TUNNEL ACTIVE", "The local API is responding."
        self._set_launch_status(
            phase,
            job_id=job_id,
            model_name=tunnel.model_name if tunnel else None,
            local_port=tunnel.local_port if tunnel else None,
            detail=detail,
        )

    def _show_session_error(
        self,
        detail: str,
        jobs: list[JobRecord] | None = None,
        tunnels: list[TunnelStatus] | None = None,
    ) -> None:
        """Show a local session inspection error on the UI thread."""
        self._show_sessions(
            jobs if jobs is not None else self._visible_jobs,
            tunnels if tunnels is not None else list(self._tunnels_by_job.values()),
            error=detail,
        )

    def _forget_closed_tunnel(self, job_id: str) -> None:
        """Apply known local cleanup even if the following scheduler query fails."""
        self._tunnels_by_job.pop(job_id, None)
        self._show_sessions(
            self._visible_jobs,
            list(self._tunnels_by_job.values()),
            error=self._session_error,
        )

    def _show_submitted_session(self, record: JobRecord) -> None:
        """Make a submitted job selectable while its server is still starting."""
        self._show_sessions(
            [
                record,
                *[job for job in self._visible_jobs if job.job_id != record.job_id],
            ],
            list(self._tunnels_by_job.values()),
            error=self._session_error,
        )
        self.query_one("#jobs", DataTable).move_cursor(row=0)
        self._show_session_help(0)

    def _connection_progress(self, job_id: str) -> str | None:
        if not self._busy or job_id != self._operation_job_id:
            return None
        return {
            "QUEUED": "Queued on MN5",
            "STARTING": "Starting server",
            "READY": "Server ready",
            "OPENING TUNNEL": "Connecting…",
        }.get(self._operation_phase or "")

    def _show_session_help(self, index: int) -> None:
        if not 0 <= index < len(self._visible_jobs):
            return
        job = self._visible_jobs[index]
        tunnel = self._tunnels_by_job.get(job.job_id)
        progress = self._connection_progress(job.job_id)
        if self._session_error:
            summary = Text("Status unavailable\n", style="bold")
            summary.append(f"{job.model_name} · Job {job.job_id}\n", style="default")
            summary.append(
                "Refresh to verify the job and local connection.", style="default"
            )
            detail = (
                "This session could not be verified. "
                + ("Disconnect can still clean up its local tunnel. " if tunnel else "")
                + "\n"
                + self._session_error
            )
        elif progress:
            summary = Text(f"{progress}\n", style="bold")
            summary.append(f"{job.model_name} · Job {job.job_id}\n", style="default")
            summary.append(
                "The local API URL will appear when connected.", style="default"
            )
            detail = (
                "Stop waiting ends local readiness polling; the Slurm job keeps running."
                if self._waiting_event is not None
                else "Preparing the local connection. The Slurm job keeps running."
            )
        elif tunnel and tunnel.job_active is False:
            summary = Text("Job no longer active in Slurm\n", style="bold")
            summary.append(f"{job.model_name} · Job {job.job_id}\n", style="default")
            summary.append("A local tunnel process remains open.", style="default")
            detail = (
                "The job is absent from the active Slurm queue. Disconnect removes "
                "the leftover local tunnel; it does not cancel or restart a job."
            )
        elif tunnel:
            summary = Text()
            summary.append(
                "Connected\n" if tunnel.healthy else "Tunnel not responding\n",
                style="bold" if tunnel.healthy else "bold red",
            )
            summary.append(f"{job.model_name} · Job {job.job_id}\n")
            summary.append(f"Local API: {tunnel.base_url}", style="bold")
            detail = (
                "Copy the local API URL into your client (c). Disconnect (d) closes "
                "only this tunnel; the Slurm job keeps running."
                if tunnel.healthy
                else "The local API did not respond. Reconnect (o) retries the "
                "tunnel after checking the server. Disconnect (d) closes only "
                "this tunnel."
            )
        else:
            summary = Text()
            summary.append("No local tunnel\n", style="")
            summary.append(f"{job.model_name} · Job {job.job_id}\n")
            summary.append("Open tunnel to use this server on your computer.")
            detail = (
                "Enter or o waits for server readiness, then opens a local API URL. "
                "You can stop waiting without cancelling the job.\n"
                f"Details: slurm-launcher "
                f"job-show {job.job_id} · logs: slurm-launcher job-log {job.job_id}"
            )
        self.query_one("#connection-summary", Static).update(summary)
        self.query_one("#session-help", Static).update(detail)
        self._sync_action_buttons()

    def _sync_action_buttons(self) -> None:
        selected_job = self._selected_job()
        tunnel = self._tunnels_by_job.get(selected_job.job_id) if selected_job else None
        tunnel_action = self.query_one("#tunnel-action", Button)
        connected = (
            tunnel is not None
            and tunnel.healthy
            and tunnel.job_active is not False
            and self._session_error is None
        )
        self.query_one("#launch-selected", Button).disabled = (
            self._busy or self._selected_model() is None
        )
        tunnel_action.disabled = (
            self._busy
            or self._session_error is not None
            or selected_job is None
            or (tunnel is not None and tunnel.job_active is False)
            or (tunnel is not None and tunnel.healthy)
        )
        tunnel_action.display = not connected
        tunnel_action.label = (
            "Connected"
            if tunnel and tunnel.healthy
            else "Reconnect"
            if tunnel
            else "Open tunnel"
        )
        if selected_job and self._connection_progress(selected_job.job_id):
            tunnel_action.label = "Connecting…"
        if self._session_error:
            tunnel_action.label = "Unverified"
        elif tunnel is not None and tunnel.job_active is False:
            tunnel_action.label = "Job inactive"
        self.query_one("#disconnect-tunnel", Button).disabled = (
            self._busy or tunnel is None
        )
        self.query_one("#copy-endpoint", Button).disabled = (
            tunnel is None
            or self._session_error is not None
            or tunnel.job_active is False
        )
        refresh = self.query_one("#refresh-sessions", Button)
        refresh.disabled = self._busy or self._refreshing
        refresh.label = (
            _outline("Checking…") if self._refreshing else _outline("Refresh sessions")
        )

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self._session_revision += 1
            self._refreshing = False
        if not busy:
            self._waiting_event = None
            self.query_one("#stop-waiting").display = False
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
            self._show_session_error(error, jobs, tunnels)
        elif jobs is not None and tunnels is not None:
            self._show_sessions(jobs, tunnels)

    def _complete_operation(self) -> None:
        """Finish an operation without starting a second background worker."""
        worker = get_current_worker()
        if worker.is_cancelled:
            return
        if worker.cancelled_event.is_set():
            self.call_later(self._finish_stopped_wait)
            return
        try:
            jobs, tunnels = self._session_snapshot()
        except SessionRefreshError as exc:
            self.call_later(
                self._finish_operation,
                exc.jobs,
                exc.tunnels,
                f"Could not inspect sessions: {exc}",
            )
        except Exception as exc:
            self.call_later(
                self._finish_operation,
                None,
                None,
                f"Could not inspect local sessions: {exc}",
            )
        else:
            self.call_later(self._finish_operation, jobs, tunnels, None)

    def _finish_stopped_wait(self) -> None:
        """Unlock a cancelled readiness wait without another remote inspection."""
        self._set_busy(False)
        self._show_sessions(
            self._visible_jobs,
            list(self._tunnels_by_job.values()),
            error=self._session_error,
        )

    def _show_details(self, index: int) -> None:
        if 0 <= index < len(self._visible_models):
            self.query_one("#details", ModelConfiguration).show_model(
                self._visible_models[index], self.service.config
            )

    def _clear_closed_banner(self) -> None:
        """Replace a transient TUNNEL CLOSED notice with current live status."""
        if self._closed_banner_timer is not None:
            self._closed_banner_timer.stop()
            self._closed_banner_timer = None
        if self._busy or self._operation_phase != "TUNNEL CLOSED":
            return
        selected = self._selected_job()
        selected_tunnel = (
            self._tunnels_by_job.get(selected.job_id) if selected else None
        )
        live: TunnelStatus | None = None
        if (
            selected_tunnel is not None
            and selected_tunnel.healthy
            and selected_tunnel.job_active is not False
        ):
            live = selected_tunnel
        else:
            for candidate in self._tunnels_by_job.values():
                if candidate.healthy and candidate.job_active is not False:
                    live = candidate
                    break
        if live is not None and self._session_error is None:
            self._set_launch_status(
                "TUNNEL ACTIVE",
                model_name=live.model_name,
                job_id=live.job_id,
                detail="The local API is responding.",
                local_port=live.local_port,
            )
            return
        self._operation_job_id = None
        self._operation_phase = None
        self.query_one("#launch-status", Static).update(
            "No launch in progress. Enter to launch · t for tunnels"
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
        if self._closed_banner_timer is not None:
            self._closed_banner_timer.stop()
            self._closed_banner_timer = None
        self._operation_job_id = job_id
        self._operation_phase = phase
        if phase not in {"QUEUED", "STARTING", "READY"}:
            self._waiting_event = None
            self.query_one("#stop-waiting").display = False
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
        if phase == "TUNNEL CLOSED":
            self._closed_banner_timer = self.set_timer(6.0, self._clear_closed_banner)
        job = self._selected_job()
        if job is not None and job.job_id == job_id:
            self._show_session_help(self.query_one("#jobs", DataTable).cursor_row)
            table = self.query_one("#jobs", DataTable)
            progress = self._connection_progress(job_id)
            if progress:
                table.update_cell(
                    job_id, "connection", Text(f"◌ {progress}", style="bold")
                )

    @on(Input.Changed, "#filter")
    def filter_models(self, event: Input.Changed) -> None:
        """Filter model names and families as the user types."""
        self._populate_models(event.value)

    @on(Input.Submitted, "#filter")
    def filter_submitted(self) -> None:
        """Enter from search returns to the filtered catalog."""
        self.query_one("#models", DataTable).focus()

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

    @on(Button.Pressed, "#model-details")
    def action_model_details(self) -> None:
        """Open the full model configuration in a scrollable dialog."""
        model = self._selected_model()
        if model is not None:
            self.push_screen(ModelDetails(model, self.service.config))

    @on(DataTable.RowHighlighted, "#jobs")
    def highlight_job(self, event: DataTable.RowHighlighted) -> None:
        """Show the selected launch's safest next actions."""
        self._show_session_help(event.cursor_row)
        job = self._selected_job()
        if (
            not self._busy
            and self._operation_phase == "TUNNEL CLOSED"
            and (job is None or job.job_id != self._operation_job_id)
        ):
            self._clear_closed_banner()

    @on(DataTable.RowSelected, "#jobs")
    def select_job(self) -> None:
        """Connect to the selected session; Enter never disconnects."""
        self.action_attach_selected()

    @on(Button.Pressed, "#tunnel-action")
    def tunnel_action_button(self) -> None:
        """Connect to the selected session; Enter never disconnects."""
        self.action_attach_selected()

    @on(Button.Pressed, "#refresh-sessions")
    def refresh_sessions_button(self) -> None:
        """Refresh local job and tunnel state."""
        self.action_refresh_sessions()

    def _begin_wait(self, cancel_event: Event) -> None:
        """Offer cancellation of readiness polling while keeping the job alive."""
        self._waiting_event = cancel_event
        button = self.query_one("#stop-waiting", Button)
        button.disabled = False
        button.display = True
        job = self._selected_job()
        if job is not None:
            self._show_session_help(self.query_one("#jobs", DataTable).cursor_row)

    def _begin_tunnel(self, model_name: str, job_id: str, cancel_event: Event) -> bool:
        """Finish the cancellable wait before starting the SSH connection."""
        if cancel_event.is_set():
            return False
        self._set_launch_status(
            "OPENING TUNNEL",
            model_name=model_name,
            job_id=job_id,
            detail="The server is ready; opening the local SSH tunnel…",
        )
        return True

    @on(Button.Pressed, "#stop-waiting")
    def stop_waiting(self) -> None:
        """Interrupt local readiness polling without cancelling the worker."""
        if self._waiting_event is not None:
            self._waiting_event.set()
            self.query_one("#stop-waiting", Button).disabled = True

    def action_focus_filter(self) -> None:
        """Focus and select the model filter."""
        self.query_one(TabbedContent).active = "models-tab"
        filter_input = self.query_one("#filter", Input)
        filter_input.focus()
        filter_input.select_all()

    def action_reload_models(self) -> None:
        """Reload tracked catalog changes without restarting the TUI."""
        selected = self._selected_model()
        self._load_models(str(selected["model_name"]) if selected else None)
        self.notify(f"Loaded {len(self._all_models)} models.")

    def action_refresh_sessions(self) -> None:
        """Refresh local session and tunnel state."""
        if self._busy:
            self.notify("Another local operation is in progress.", severity="warning")
            return
        if self._refreshing:
            return
        self._clear_closed_banner()
        self._refresh_sessions()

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
        if mode == "tunnel":
            self.action_focus_sessions()
        self._launch_worker(str(model["model_name"]), mode == "tunnel")

    def action_focus_sessions(self) -> None:
        """Open the tunnel workspace without changing a connection."""
        self.query_one(TabbedContent).active = "sessions-tab"
        self.query_one("#jobs", DataTable).focus()

    def action_focus_models(self) -> None:
        """Open the model catalog."""
        self.query_one(TabbedContent).active = "models-tab"
        self.query_one("#models", DataTable).focus()

    def action_cursor_down(self) -> None:
        """Move the active table cursor down with a vim-style key."""
        focused = self.focused
        if isinstance(focused, DataTable) and focused.id in {"models", "jobs"}:
            focused.action_cursor_down()

    def action_cursor_up(self) -> None:
        """Move the active table cursor up with a vim-style key."""
        focused = self.focused
        if isinstance(focused, DataTable) and focused.id in {"models", "jobs"}:
            focused.action_cursor_up()

    @on(Button.Pressed, "#disconnect-tunnel")
    def disconnect_button(self) -> None:
        """Disconnect only the selected session."""
        self.action_close_tunnel()

    @on(Button.Pressed, "#copy-endpoint")
    def action_copy_endpoint(self) -> None:
        """Copy the selected session's OpenAI-compatible base URL."""
        job = self._selected_job()
        tunnel = self._tunnels_by_job.get(job.job_id) if job else None
        if tunnel:
            self.copy_to_clipboard(tunnel.base_url)
            self.notify("Endpoint copied (requires terminal clipboard support).")
        else:
            self.notify("The selected launch has no managed endpoint.")

    def action_attach_selected(self) -> None:
        """Wait for and attach to a locally tracked inference job."""
        if self._busy:
            self.notify("Another local operation is in progress.", severity="warning")
            return
        job = self._selected_job()
        if job is None:
            self.notify("Select a recent launch first.", severity="warning")
            return
        tunnel = self._tunnels_by_job.get(job.job_id)
        if self._session_error or (tunnel and tunnel.job_active is False):
            self.notify(
                "Refresh sessions to verify an active job before connecting.",
                severity="warning",
            )
            return
        if tunnel and tunnel.healthy:
            self.notify(f"Already connected: {tunnel.base_url}")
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
            self.call_later(self._begin_wait, worker.cancelled_event)
            status = self.service.wait(
                job.job_id,
                progress=report_remote,
                cancel_event=worker.cancelled_event,
            )
            if not self.call_from_thread(
                self._begin_tunnel, job.model_name, job.job_id, worker.cancelled_event
            ):
                raise WaitCancelledError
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
            if not worker.is_cancelled:
                self.call_later(
                    self._set_launch_status,
                    "WAIT STOPPED",
                    model_name=job.model_name,
                    job_id=job.job_id,
                    detail="Stopped waiting locally. Open tunnel to try again.",
                )
        except Exception as exc:
            if not worker.is_cancelled:
                self.call_later(
                    self._set_launch_status,
                    "TUNNEL ERROR",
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
            self.call_later(self._forget_closed_tunnel, tunnel.job_id)
            if tunnel.job_active is False:
                detail = (
                    "Leftover local tunnel removed (job was already inactive)."
                    if closed
                    else "Leftover tunnel was already closed."
                )
            else:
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
            self.call_later(self.notify, detail)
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
        opening_tunnel = False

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
            self.call_later(self._show_submitted_session, record)
            if not open_tunnel:
                return
            self.call_later(
                self._set_launch_status,
                "STARTING",
                model_name=model_name,
                job_id=job_id,
                detail="Checking server readiness before opening a local tunnel…",
            )
            self.call_later(self._begin_wait, worker.cancelled_event)
            status = self.service.wait(
                job_id,
                progress=report_remote,
                cancel_event=worker.cancelled_event,
            )
            if not self.call_from_thread(
                self._begin_tunnel, model_name, job_id, worker.cancelled_event
            ):
                raise WaitCancelledError
            opening_tunnel = True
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
            if not worker.is_cancelled:
                self.call_later(
                    self._set_launch_status,
                    "WAIT STOPPED",
                    model_name=model_name,
                    job_id=job_id,
                    detail="Stopped waiting locally. Open tunnel to connect later.",
                )
        except Exception as exc:
            if not worker.is_cancelled:
                self.call_later(
                    self._set_launch_status,
                    "TUNNEL ERROR" if opening_tunnel else "FAILED",
                    model_name=model_name,
                    job_id=job_id,
                    detail=str(exc),
                )
        finally:
            self._complete_operation()


def run_ui(service: MN5Service) -> None:
    """Run the interactive model browser and launcher."""
    MN5App(service).run()
