"""Unified local command-line interface for MareNostrum 5 inference."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable, ParamSpec, TypeVar, cast

import click
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

from vec_inf.mn5.config import (
    MN5Config,
    find_config_path,
    load_config,
    write_config,
)
from vec_inf.mn5.doctor import checks_ok
from vec_inf.mn5.jobs import JobStatus
from vec_inf.mn5.remote import CommandError
from vec_inf.mn5.service import MN5Service
from vec_inf.mn5.ui import run_ui


CONSOLE = Console()
P = ParamSpec("P")
R = TypeVar("R")


@dataclass
class AppContext:
    """Shared CLI options and lazily loaded service."""

    config_path: Path | None
    json_output: bool
    _service: MN5Service | None = None

    @property
    def service(self) -> MN5Service:
        """Load configuration and construct the service on first use."""
        if self._service is None:
            self._service = MN5Service(load_config(self.config_path))
        return self._service


def _json_default(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(cast(Any, value))
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot encode {type(value).__name__}")


def emit_json(value: object) -> None:
    """Print stable machine-readable output."""
    click.echo(json.dumps(value, default=_json_default, indent=2))


def progress_callback(app: AppContext) -> Callable[[str], None] | None:
    """Return a human progress renderer while keeping JSON output clean."""
    if app.json_output:
        return None
    return lambda message: CONSOLE.print(f"[cyan]→[/cyan] {message}")


def wait_progress_callback(
    app: AppContext,
) -> Callable[[JobStatus], None] | None:
    """Print lifecycle transitions without repeating every poll."""
    if app.json_output:
        return None
    previous: tuple[str, str, str | None] | None = None

    def report(status: JobStatus) -> None:
        nonlocal previous
        current = (status.slurm_state, status.server_state, status.reason)
        if current == previous:
            return
        previous = current
        detail = f" — {status.reason}" if status.reason else ""
        CONSOLE.print(
            f"[cyan]→[/cyan] Job {status.job_id}: "
            f"Slurm {status.slurm_state}, server {status.server_state}{detail}"
        )

    return report


def command_errors(function: Callable[P, R]) -> Callable[P, R]:
    """Convert service errors into concise Click errors."""

    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return function(*args, **kwargs)
        except click.ClickException:
            raise
        except (CommandError, OSError, ValueError) as exc:
            raise click.ClickException(str(exc)) from exc

    return wrapped


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="vec-inf-mn5", prog_name="vec-inf-mn5")
@click.option(
    "--config",
    "config_path",
    type=click.Path(path_type=Path, dir_okay=False),
    help="Path to mn5.local.yaml.",
)
@click.option("--json", "json_output", is_flag=True, help="Emit JSON output.")
@click.pass_context
def cli(ctx: click.Context, config_path: Path | None, json_output: bool) -> None:
    """Launch and manage inference servers on BSC MareNostrum 5."""
    ctx.obj = AppContext(config_path=config_path, json_output=json_output)


@cli.command()
@click.option("--remote-user", prompt="MN5 username", help="BSC login username.")
@click.option("--account", default="bsc70", show_default=True)
@click.option(
    "--local-port", default=5678, show_default=True, type=click.IntRange(1, 65535)
)
@click.option(
    "--remote-checkout", type=str, help="Override the derived remote checkout."
)
@click.option(
    "--remote-work-dir", type=str, help="Override the derived scratch work dir."
)
@click.option(
    "--sync/--no-sync", "run_sync", default=False, help="Synchronize immediately."
)
@click.option(
    "--doctor/--no-doctor", "run_doctor", default=True, help="Run checks afterward."
)
@click.option("--force", is_flag=True, help="Replace an existing local configuration.")
@click.pass_obj
@command_errors
def setup(
    app: AppContext,
    remote_user: str,
    account: str,
    local_port: int,
    remote_checkout: str | None,
    remote_work_dir: str | None,
    run_sync: bool,
    run_doctor: bool,
    force: bool,
) -> None:
    """Create the local MN5 configuration, optionally sync, then diagnose."""
    config = MN5Config(
        remote_user=remote_user,
        account=account,
        local_port=local_port,
        remote_checkout=remote_checkout,
        remote_work_dir=remote_work_dir,
    )
    path = find_config_path(app.config_path)
    if path.exists() and not force:
        raise click.ClickException(
            f"Configuration already exists: {path}. Edit it or rerun setup with --force."
        )
    write_config(config, path)
    app._service = MN5Service(config)
    if not app.json_output:
        CONSOLE.print(f"[green]Wrote[/green] {path}")
        CONSOLE.print(f"Remote checkout: {config.checkout}")
        CONSOLE.print(f"Remote work dir: {config.work_dir}")
    sync_result = None
    if run_sync:
        sync_result = app.service.sync(progress=progress_callback(app))
        if not app.json_output:
            CONSOLE.print(f"[green]Synchronized[/green] {sync_result.checkout}")
    results = None
    if run_doctor:
        results = app.service.diagnose()
        if not app.json_output:
            _render_doctor(results, json_output=False)
    if app.json_output:
        emit_json(
            {
                "config": str(path),
                "resolved": config,
                "sync": sync_result,
                "doctor": results,
            }
        )
    if results is not None and not checks_ok(results):
        raise click.exceptions.Exit(1)


@cli.command("config")
@click.pass_obj
@command_errors
def show_config(app: AppContext) -> None:
    """Show fully resolved configuration and derived paths."""
    config = app.service.config
    payload = {
        **config.model_dump(),
        "checkout": config.checkout,
        "work_dir": config.work_dir,
        "remote_cli_venv": config.remote_cli_venv,
        "remote_config_dir": config.remote_config_dir,
    }
    if app.json_output:
        emit_json(payload)
        return
    table = Table(show_header=False)
    table.add_column(style="bold cyan")
    table.add_column()
    for key, value in payload.items():
        table.add_row(key, str(value))
    CONSOLE.print(table)


@cli.command()
@click.option("--model", "model_name", help="Also validate this model's weights.")
@click.pass_obj
@command_errors
def doctor(app: AppContext, model_name: str | None) -> None:
    """Run read-only local, remote, and deployment checks."""
    results = app.service.diagnose(model_name)
    _render_doctor(results, json_output=app.json_output)
    if not checks_ok(results):
        raise click.exceptions.Exit(1)


def _render_doctor(results: list[Any], json_output: bool) -> None:
    if json_output:
        emit_json(results)
        return
    table = Table("Check", "Result", "Detail")
    for check in results:
        table.add_row(
            check.name,
            "[green]PASS[/green]" if check.ok else "[red]FAIL[/red]",
            check.detail,
        )
    CONSOLE.print(table)


@cli.command()
@click.pass_obj
@command_errors
def sync(app: AppContext) -> None:
    """Safely deploy this checkout and run remote `uv sync --frozen`."""
    result = app.service.sync(progress=progress_callback(app))
    if app.json_output:
        emit_json(result)
    else:
        CONSOLE.print(f"[green]Synchronized[/green] {result.checkout}")
        CONSOLE.print(f"Source fingerprint: {result.fingerprint}")


@cli.command()
@click.argument("model_name", required=False)
@click.pass_obj
@command_errors
def models(app: AppContext, model_name: str | None) -> None:
    """List MN5 models or show one resolved model definition."""
    if model_name:
        emit_json(app.service.resolved_model(model_name))
        return
    entries = [
        app.service.resolved_model(str(model["model_name"]))
        for model in app.service.models()
    ]
    if app.json_output:
        emit_json(entries)
        return
    table = Table("Model", "Type", "Nodes", "GPUs/node", "Time")
    for item in entries:
        table.add_row(
            str(item["model_name"]),
            str(item.get("model_type", "-")),
            str(item.get("num_nodes", 1)),
            str(item.get("gpus_per_node", "-")),
            str(item.get("time", "default")),
        )
    CONSOLE.print(table)


@cli.command()
@click.argument("model_name", required=False)
@click.option(
    "--wait", "wait_for_ready", is_flag=True, help="Wait for server readiness."
)
@click.option("--tunnel", is_flag=True, help="Wait and attach a local tunnel.")
@click.option("--port", type=click.IntRange(1, 65535), help="Local tunnel port.")
@click.option(
    "--background/--foreground",
    default=True,
    help="Detach the tunnel after connecting (the default).",
)
@click.pass_obj
@command_errors
def launch(
    app: AppContext,
    model_name: str | None,
    wait_for_ready: bool,
    tunnel: bool,
    port: int | None,
    background: bool,
) -> None:
    """Submit an MN5 model; optionally wait and create a tunnel."""
    chosen = model_name or app.service.config.default_model
    record = app.service.launch(chosen, progress=progress_callback(app))
    if not app.json_output:
        CONSOLE.print(f"[green]Submitted[/green] {chosen} as job {record.job_id}")
        CONSOLE.print("The job will remain submitted if this command exits.")
    status = None
    attachment = None
    if wait_for_ready or tunnel:
        status = app.service.wait(
            record.job_id,
            progress=wait_progress_callback(app),
        )
        if not app.json_output:
            CONSOLE.print(f"[green]Ready[/green] {status.base_url}")
    if tunnel:
        attachment = app.service.attach(record.job_id, port=port, background=background)
        if not app.json_output and background:
            CONSOLE.print(
                f"[green]Connected[/green] {attachment.base_url} "
                f"(job {record.job_id}, PID {attachment.pid})"
            )
    if app.json_output:
        emit_json({"job": record, "status": status, "tunnel": attachment})


@cli.command()
@click.argument("job_id")
@click.option("--port", type=click.IntRange(1, 65535))
@click.option(
    "--background/--foreground",
    default=True,
    help="Detach the tunnel after connecting (the default).",
)
@click.option(
    "--wait/--no-wait",
    "wait_for_ready",
    default=True,
    help="Wait for server readiness before connecting (the default).",
)
@click.pass_obj
@command_errors
def attach(
    app: AppContext,
    job_id: str,
    port: int | None,
    background: bool,
    wait_for_ready: bool,
) -> None:
    """Attach a managed local tunnel to an existing job."""
    if wait_for_ready:
        app.service.wait(job_id, progress=wait_progress_callback(app))
    attachment = app.service.attach(job_id, port=port, background=background)
    if app.json_output:
        emit_json(attachment)
    elif background:
        action = "Reused" if attachment.reused else "Connected"
        CONSOLE.print(
            f"[green]{action}[/green] {attachment.base_url} "
            f"(job {job_id}, PID {attachment.pid})"
        )


@cli.command("close-tunnel")
@click.argument("job_id", required=False)
@click.pass_obj
@command_errors
def close_tunnel(app: AppContext, job_id: str | None) -> None:
    """Close one or all managed tunnels without cancelling Slurm jobs."""
    closed = app.service.close_tunnel(job_id)
    if app.json_output:
        emit_json({"closed_job_ids": closed, "jobs": "unchanged"})
    elif not closed:
        CONSOLE.print("No active managed tunnel to close.")
    else:
        CONSOLE.print(
            "Closed the managed tunnel for job(s) "
            + ", ".join(closed)
            + "; Slurm jobs are unchanged."
        )


def _submitted_label(value: str) -> str:
    """Format a persisted UTC timestamp compactly for terminal tables."""
    try:
        submitted = datetime.fromisoformat(value).astimezone(timezone.utc)
    except ValueError:
        return value
    return submitted.strftime("%m-%d %H:%M")


@cli.command()
@click.pass_obj
@command_errors
def recent(app: AppContext) -> None:
    """List this application's locally tracked inference launches."""
    jobs = app.service.list_jobs()
    tunnels = app.service.list_tunnels()
    if app.json_output:
        emit_json({"jobs": jobs, "tunnels": tunnels})
        return
    if not jobs:
        CONSOLE.print("No locally tracked inference launches.")
        CONSOLE.print("Use slurm-launcher jobs for cluster-wide job history.")
        return

    tunnels_by_job = {tunnel.job_id: tunnel for tunnel in tunnels}
    table = Table(box=None, padding=(0, 1))
    table.add_column("Job", no_wrap=True)
    table.add_column("Model", overflow="fold")
    table.add_column("Submitted", no_wrap=True)
    table.add_column("Local endpoint", no_wrap=True)
    table.add_column("Next", no_wrap=True)
    for job in jobs:
        tunnel = tunnels_by_job.get(job.job_id)
        endpoint = tunnel.base_url if tunnel else "-"
        next_action = f"close-tunnel {job.job_id}" if tunnel else f"attach {job.job_id}"
        table.add_row(
            job.job_id,
            job.model_name,
            _submitted_label(job.submitted_at),
            endpoint,
            next_action,
        )
    CONSOLE.print(table)
    CONSOLE.print(
        "Local history only. Use slurm-launcher job-show JOB_ID for scheduler state."
    )


@cli.command()
@click.pass_obj
@command_errors
def tunnels(app: AppContext) -> None:
    """List locally managed SSH tunnels without contacting MN5."""
    records = app.service.list_tunnels()
    if app.json_output:
        emit_json(records)
        return
    if not records:
        CONSOLE.print("No active managed tunnels.")
        return
    table = Table("Status", "Job", "Model", "Endpoint", "PID", "Served models")
    for tunnel in records:
        table.add_row(
            f"[green]{tunnel.state}[/green]"
            if tunnel.healthy
            else f"[red]{tunnel.state}[/red]",
            tunnel.job_id,
            tunnel.model_name,
            tunnel.base_url,
            str(tunnel.pid),
            ", ".join(tunnel.served_models) or "-",
        )
    CONSOLE.print(table)
    CONSOLE.print("Close one: uv run vec-inf-mn5 close-tunnel JOB_ID")
    CONSOLE.print("Close all: uv run vec-inf-mn5 close-tunnel")


@cli.command()
@click.pass_obj
@command_errors
def ui(app: AppContext) -> None:
    """Browse model configurations and launch the selected profile."""
    run_ui(app.service)


def main() -> None:
    """Run the MN5 CLI entry point."""
    cli()


if __name__ == "__main__":
    main()
