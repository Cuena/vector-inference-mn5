"""Unified local command-line interface for MareNostrum 5 inference."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable, ParamSpec, TypeVar, cast

import click
from pydantic import BaseModel
from rich.console import Console
from rich.table import Table

from vec_inf.benchmark.spec import load_overrides, load_suite
from vec_inf.mn5.config import (
    MN5Config,
    find_config_path,
    load_config,
    load_site_defaults,
    write_config,
)
from vec_inf.mn5.doctor import checks_ok
from vec_inf.mn5.jobs import JobStatus
from vec_inf.mn5.remote import CommandError
from vec_inf.mn5.service import MN5Service, resolve_model_profile
from vec_inf.mn5.tunnel import TunnelStatus
from vec_inf.mn5.ui import run_ui


CONSOLE = Console()
_ALL_TUNNELS = "__all__"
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
@click.option("--account", help="Slurm account (defaults to site.yaml).")
@click.option(
    "--local-port",
    type=click.IntRange(1, 65535),
    help="First tunnel port (defaults to site.yaml).",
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
    account: str | None,
    local_port: int | None,
    remote_checkout: str | None,
    remote_work_dir: str | None,
    run_sync: bool,
    run_doctor: bool,
    force: bool,
) -> None:
    """Create the local MN5 configuration, optionally sync, then diagnose."""
    path = find_config_path(app.config_path)
    if path.exists() and not force:
        raise click.ClickException(
            f"Configuration already exists: {path}. Edit it or rerun setup with --force."
        )
    overrides = {
        "remote_user": remote_user,
        "account": account,
        "local_port": local_port,
        "remote_checkout": remote_checkout,
        "remote_work_dir": remote_work_dir,
    }
    config = MN5Config.model_validate(
        {
            **load_site_defaults(),
            **{key: value for key, value in overrides.items() if value is not None},
        }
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
@click.option(
    "--experimental", is_flag=True, help="Inspect the named experimental profile."
)
@click.pass_obj
@command_errors
def doctor(app: AppContext, model_name: str | None, experimental: bool) -> None:
    """Run read-only local, remote, and deployment checks."""
    results = (
        app.service.diagnose(model_name, experimental=True)
        if experimental
        else app.service.diagnose(model_name)
    )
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
@click.option(
    "--experimental", is_flag=True, help="Select the separate candidate catalog."
)
@click.pass_obj
@command_errors
def models(app: AppContext, model_name: str | None, experimental: bool) -> None:
    """List MN5 models or show one resolved model definition."""
    if model_name:
        if experimental:
            emit_json(
                resolve_model_profile(
                    app.service.experimental_model(model_name), app.service.config
                )
            )
            return
        emit_json(app.service.resolved_model(model_name))
        return
    source = app.service.experimental_models() if experimental else app.service.models()
    entries = (
        [resolve_model_profile(model, app.service.config) for model in source]
        if experimental
        else [app.service.resolved_model(str(model["model_name"])) for model in source]
    )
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
    "--experimental",
    is_flag=True,
    help="Explicitly launch a candidate or historical recipe.",
)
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
    experimental: bool,
) -> None:
    """Submit an MN5 model; optionally wait and create a tunnel."""
    chosen = model_name or app.service.config.default_model
    if not chosen:
        raise click.UsageError(
            "Choose a model explicitly: vec-inf-mn5 launch MODEL_NAME "
            "(see `vec-inf-mn5 models`; use --experimental for candidate recipes)."
        )
    if experimental:
        record = app.service.launch(
            chosen, progress=progress_callback(app), experimental=True
        )
    else:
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


def _tunnel_table(records: list[TunnelStatus], *, choices: bool = False) -> Table:
    """Render tunnel health consistently for listing and interactive cleanup."""
    if choices:
        table = Table("#", "Status", "Job", "Model", "Endpoint")
    else:
        table = Table("Status", "Job", "Model", "Endpoint", "PID", "Served models")
    for index, tunnel in enumerate(records, start=1):
        status = (
            f"[green]{tunnel.state}[/green]"
            if tunnel.healthy
            else f"[red]{tunnel.state}[/red]"
        )
        if choices:
            cells = [
                str(index),
                status,
                tunnel.job_id,
                tunnel.model_name,
                tunnel.base_url,
            ]
        else:
            cells = [
                status,
                tunnel.job_id,
                tunnel.model_name,
                tunnel.base_url,
                str(tunnel.pid),
                ", ".join(tunnel.served_models) or "-",
            ]
        table.add_row(*cells)
    return table


def _stdin_is_interactive() -> bool:
    """Return whether a tunnel selection prompt can be answered."""
    return sys.stdin.isatty()


def _prompt_tunnel(records: list[TunnelStatus]) -> str | None:
    """Ask which live tunnel to close; return a job ID, all sentinel, or None."""
    CONSOLE.print(_tunnel_table(records, choices=True))
    while True:
        answer = (
            click.prompt(
                "Close tunnel number, 'a' for all, or 'q' to cancel [q]",
                default="q",
                show_default=False,
                type=str,
            )
            .strip()
            .lower()
        )
        if answer in {"q", "quit"}:
            return None
        if answer in {"a", "all"}:
            return _ALL_TUNNELS
        if answer.isdigit() and 1 <= int(answer) <= len(records):
            return records[int(answer) - 1].job_id
        CONSOLE.print(
            f"[yellow]Enter 1-{len(records)}, 'a' for all, or 'q' to cancel.[/yellow]"
        )


@cli.command("close-tunnel")
@click.argument("job_id", required=False)
@click.option(
    "--all",
    "close_all",
    is_flag=True,
    help="Close every managed tunnel without prompting.",
)
@click.pass_obj
@command_errors
def close_tunnel(app: AppContext, job_id: str | None, close_all: bool) -> None:
    """Close one or all managed tunnels without cancelling Slurm jobs."""
    if job_id is not None and close_all:
        raise click.UsageError("Pass JOB_ID or --all, not both.")

    if job_id is None and not close_all and not app.json_output:
        records = app.service.list_tunnels()
        if not records:
            CONSOLE.print("No active managed tunnel to close.")
            return
        # Keep scripted invocations working: without a TTY, no argument still
        # means "close all", matching the pre-picker behavior.
        if len(records) == 1 or not _stdin_is_interactive():
            close_all = True
        else:
            selection = _prompt_tunnel(records)
            if selection is None:
                CONSOLE.print("No tunnel closed.")
                return
            if selection == _ALL_TUNNELS:
                close_all = True
            else:
                job_id = selection

    closed = app.service.close_tunnel(None if close_all else job_id)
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
        next_action = "close-tunnel" if tunnel else f"attach {job.job_id}"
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
    CONSOLE.print(_tunnel_table(records))
    CONSOLE.print("Close one: uv run vec-inf-mn5 close-tunnel (choose interactively)")
    CONSOLE.print("Close all: uv run vec-inf-mn5 close-tunnel --all")


@cli.group()
def bench() -> None:
    """Run bounded official vLLM benchmarks inside their Slurm allocations."""


def _render_benchmark(payload: dict[str, Any]) -> None:
    """Show useful token-based metrics without misleading stream-event peaks."""
    summary = payload["summary"]
    CONSOLE.print(f"Job {payload['job']['job_id']}: {payload['job']['state']}")
    table = Table(
        "Case", "Runs", "Requests", "Output tok/s", "p50 TTFT ms", "p50 TPOT ms"
    )
    for row in summary["results"]:
        values = []
        for key in ("output_throughput", "median_ttft_ms", "median_tpot_ms"):
            metric = row.get(key)
            values.append(f"{metric['median']:.2f}" if metric else "-")
        table.add_row(row["case"], str(row["runs"]), str(row["completed"]), *values)
    CONSOLE.print(table)
    CONSOLE.print(
        "Median across repeats; throughput includes prefill and all concurrent requests."
    )
    if not summary.get("eligible_for_comparison"):
        CONSOLE.print(
            "[yellow]Incomplete/failed run: these partial results are not eligible for comparison.[/yellow]"
        )
    CONSOLE.print(f"Artifacts: {payload['job']['results_dir']}")


@bench.command("run")
@click.argument("model_name")
@click.option(
    "--experimental",
    is_flag=True,
    help="Use an explicit candidate profile rather than the verified catalog.",
)
@click.option(
    "--suite",
    "suite_path",
    required=True,
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
)
@click.option(
    "--overrides",
    "overrides_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="Per-trial YAML overrides; the model catalog is unchanged.",
)
@click.option(
    "--dry-run", is_flag=True, help="Resolve and render sbatch without submitting."
)
@click.option(
    "--wait", "wait_for_completion", is_flag=True, help="Wait for benchmark completion."
)
@click.option(
    "--wait-timeout", default=10800, type=click.IntRange(min=1), show_default=True
)
@click.pass_obj
@command_errors
def bench_run(
    app: AppContext,
    model_name: str,
    suite_path: Path,
    overrides_path: Path | None,
    dry_run: bool,
    wait_for_completion: bool,
    wait_timeout: int,
    experimental: bool,
) -> None:
    """Start the selected profile, run a fixed suite, save results and exit."""
    if dry_run and wait_for_completion:
        raise click.UsageError("--dry-run and --wait cannot be combined")
    suite = load_suite(suite_path)
    overrides = load_overrides(overrides_path)
    options: dict[str, Any] = {"dry_run": dry_run, "progress": progress_callback(app)}
    if experimental:
        options["experimental"] = True
    result = app.service.benchmark(model_name, suite, overrides, **options)
    if dry_run:
        if app.json_output:
            emit_json(result)
        else:
            CONSOLE.print("Dry run: no job submitted.")
            click.echo(result["sbatch_script"])
        return
    if not app.json_output:
        CONSOLE.print(
            f"[green]Submitted benchmark[/green] {result['job_id']}: {model_name}"
        )
        CONSOLE.print(f"Results: {result['results_dir']}")
    if wait_for_completion:
        previous: tuple[object, ...] = ()

        def report(status: dict[str, Any]) -> None:
            nonlocal previous
            case = (status.get("runtime") or {}).get("current_case")
            current = (status["slurm_state"], status["state"], case)
            if current != previous:
                CONSOLE.print(
                    f"[cyan]→[/cyan] {status['slurm_state']} / {status['state']} {case or ''}"
                )
                previous = current

        payload = app.service.benchmarks.wait(
            str(result["job_id"]),
            timeout=wait_timeout,
            progress=None if app.json_output else report,
        )
        if app.json_output:
            emit_json(payload)
        else:
            _render_benchmark(payload)
    elif app.json_output:
        # Keep submission replies small for autonomous callers.
        emit_json(
            {
                key: result[key]
                for key in (
                    "job_id",
                    "model_name",
                    "run_id",
                    "suite_sha256",
                    "results_dir",
                )
            }
        )


@bench.command("status")
@click.argument("job_id")
@click.pass_obj
@command_errors
def bench_status(app: AppContext, job_id: str) -> None:
    """Read scheduler and benchmark progress without a tunnel."""
    payload = app.service.benchmarks.status(job_id)
    if app.json_output:
        emit_json(payload)
    else:
        CONSOLE.print(f"Job {job_id}: {payload['slurm_state']} / {payload['state']}")
        runtime = payload.get("runtime") or {}
        if runtime.get("current_case"):
            CONSOLE.print(f"Case: {runtime['current_case']}")
        if error := runtime.get("error") or payload.get("reason"):
            CONSOLE.print(str(error))


@bench.command("results")
@click.argument("job_id")
@click.pass_obj
@command_errors
def bench_results(app: AppContext, job_id: str) -> None:
    """Show repeat aggregates, or emit per-run metrics and aggregates as JSON."""
    payload = app.service.benchmarks.results(job_id)
    if app.json_output:
        emit_json(payload)
    else:
        _render_benchmark(payload)


@bench.command("list")
@click.pass_obj
@command_errors
def bench_list(app: AppContext) -> None:
    """List benchmark submissions separately from inference servers."""
    records = app.service.benchmarks.list()
    if app.json_output:
        emit_json(records)
    else:
        table = Table("Job", "Model", "Submitted", "Results")
        for row in records:
            table.add_row(
                row.job_id,
                row.model_name,
                _submitted_label(row.submitted_at),
                row.remote_json_path or "-",
            )
        CONSOLE.print(table)


@bench.command("cancel")
@click.argument("job_id")
@click.pass_obj
@command_errors
def bench_cancel(app: AppContext, job_id: str) -> None:
    """Cancel one tracked benchmark job, including its serving processes."""
    app.service.benchmarks.cancel(job_id)
    if app.json_output:
        emit_json({"job_id": job_id, "cancellation_requested": True})
    else:
        CONSOLE.print(f"Requested cancellation of benchmark {job_id}")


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
