#!/usr/bin/env -S uv run --quiet
"""Print a shareable SSH tunnel command for a tracked MN5 inference job."""

import shlex
from pathlib import Path
from urllib.parse import urlsplit

import click

from vec_inf.mn5.config import load_config
from vec_inf.mn5.remote import CommandError, RemoteRunner, extract_json_object
from vec_inf.mn5.state import StateStore


_READ_ENDPOINT = """\
set -e
state=$(squeue -h -j "$1" -o %T)
if [ "$state" != RUNNING ]; then
    printf 'Slurm state: %s\\n' "${state:-not in queue}" >&2
    exit 1
fi
exec python3 -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as metadata:
    print(json.dumps({"server_address": json.load(metadata).get("server_address")}))
' "$2"
"""


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("job_id")
@click.argument("local_port", required=False, type=click.IntRange(1, 65535))
@click.option("--user", default="YOUR_BSC_USER", help="Recipient's BSC username.")
def main(job_id: str, local_port: int | None, user: str) -> None:
    """Print, but do not open, a tunnel to JOB_ID on LOCAL_PORT."""
    try:
        record = StateStore().load(job_id)
        if not record.remote_json_path:
            raise CommandError(f"No remote metadata path recorded for job {job_id}")
        config = load_config(start=Path(__file__).resolve().parent)
        result = RemoteRunner(config).script(
            record.remote_host,
            _READ_ENDPOINT,
            [job_id, record.remote_json_path],
            timeout=20,
        )
        result.require_success(f"Could not read the endpoint for job {job_id}")
        address = extract_json_object(result.stdout).get("server_address")
        if not isinstance(address, str) or not address:
            raise CommandError(f"Job {job_id} has not published a server address yet")
        endpoint = urlsplit(address)
        host, port = endpoint.hostname, endpoint.port
        if endpoint.scheme not in {"http", "https"} or not host or not port:
            raise CommandError(f"Job {job_id} published an invalid server address")
    except (CommandError, OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    if ":" in host:
        host = f"[{host}]"
    forward = f"127.0.0.1:{local_port or config.local_port}:{host}:{port}"
    login_host = record.remote_host.rsplit("@", 1)[-1]
    command = [
        "ssh",
        "-N",
        "-o",
        "ExitOnForwardFailure=yes",
        "-L",
        forward,
        "--",
        f"{user}@{login_host}",
    ]
    click.echo(shlex.join(command))


if __name__ == "__main__":
    main()
