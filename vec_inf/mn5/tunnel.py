"""Managed local SSH tunnels that never own the remote Slurm job."""

from __future__ import annotations

import json
import os
import shlex
import signal
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from urllib import request
from urllib.parse import urlparse

from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.jobs import JobManager
from vec_inf.mn5.remote import CommandError, RemoteRunner
from vec_inf.mn5.state import JobRecord, StateStore


@dataclass(frozen=True)
class TunnelAttachment:
    """Result of opening or reusing a managed tunnel."""

    job_id: str
    model_name: str
    local_port: int
    pid: int
    reused: bool = False

    @property
    def base_url(self) -> str:
        """Return the local OpenAI-compatible API base URL."""
        return f"http://127.0.0.1:{self.local_port}/v1"


@dataclass(frozen=True)
class TunnelStatus:
    """Local tunnel health and optional scheduler verification."""

    job_id: str
    model_name: str
    local_port: int
    pid: int
    healthy: bool
    served_models: tuple[str, ...]
    job_active: bool | None = None

    @property
    def state(self) -> str:
        """Return a concise user-facing health state."""
        return "HEALTHY" if self.healthy else "UNHEALTHY"

    @property
    def base_url(self) -> str:
        """Return the local OpenAI-compatible API base URL."""
        return f"http://127.0.0.1:{self.local_port}/v1"


class TunnelManager:
    """Start, inspect, and close application-owned local SSH tunnels."""

    def __init__(
        self,
        config: MN5Config,
        jobs: JobManager,
        remote: RemoteRunner | None = None,
        state: StateStore | None = None,
    ) -> None:
        self.config = config
        self.jobs = jobs
        self.remote = remote or jobs.remote
        self.state = state or jobs.state

    @staticmethod
    def port_available(port: int) -> bool:
        """Return whether a loopback TCP port can be bound."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                return False
        return True

    def _resolve_endpoint(self, job_id: str) -> tuple[str, int]:
        status = self.jobs.status(job_id)
        if status.server_state != "READY" or not status.base_url:
            raise CommandError(
                f"Job {job_id} is not ready (Slurm={status.slurm_state}, "
                f"server={status.server_state})"
            )
        parsed = urlparse(status.base_url)
        if not parsed.hostname or not parsed.port:
            raise CommandError(f"Job {job_id} returned an invalid endpoint")
        resolution = self.remote.launch(
            ["getent", "ahostsv4", parsed.hostname], timeout=15
        )
        remote_host = parsed.hostname
        if resolution.returncode == 0 and resolution.stdout.strip():
            remote_host = resolution.stdout.split()[0]
        return remote_host, parsed.port

    @staticmethod
    def _wait_until_bound(
        process: subprocess.Popen[bytes], port: int, timeout: float = 5
    ) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise CommandError(
                    "SSH tunnel exited before the forwarding socket opened"
                )
            if not TunnelManager.port_available(port):
                return
            time.sleep(0.1)
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise CommandError(
            f"SSH tunnel did not bind local port {port} within {timeout}s"
        )

    def _available_port(self, requested: int | None) -> int:
        """Resolve an explicit port or the first free port near the default."""
        if requested is not None:
            if not self.port_available(requested):
                raise CommandError(
                    f"Local port {requested} is busy. Omit --port to choose "
                    "a free port automatically."
                )
            return requested

        first = self.config.local_port
        last = min(65535, first + 99)
        for candidate in range(first, last + 1):
            if self.port_available(candidate):
                return candidate
        raise CommandError(f"No free local port found in the range {first}-{last}.")

    def _active_records(self) -> list[JobRecord]:
        """Reconcile and return every live application-owned tunnel record."""
        for record in self.state.list():
            self.reconcile(record.job_id)
        return [record for record in self.state.list() if record.tunnel_pid is not None]

    def attach(
        self, job_id: str, port: int | None = None, background: bool = False
    ) -> TunnelAttachment:
        """Open or reuse this job's managed tunnel without affecting other jobs."""
        with self.state.tunnel_locked(job_id):
            attachment, process = self._attach_locked(job_id, port, background)
        if process is None or background:
            return attachment
        try:
            process.wait()
        except KeyboardInterrupt:
            self._terminate(process)
        finally:
            with self.state.tunnel_locked(job_id):
                current = self.state.load_optional(job_id)
                if current is not None and current.tunnel_pid == process.pid:
                    self.state.update(job_id, local_port=None, tunnel_pid=None)
        return attachment

    @staticmethod
    def _terminate(process: subprocess.Popen[bytes]) -> None:
        """Reap a child even when startup or persistence fails."""
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    def _attach_locked(
        self, job_id: str, port: int | None, background: bool
    ) -> tuple[TunnelAttachment, subprocess.Popen[bytes] | None]:
        """Open or reuse a tunnel while holding the job's lifecycle lock."""
        record = self.state.load(job_id)
        self._reconcile_locked(job_id)
        current = self.state.load(job_id)

        if (
            current is not None
            and current.local_port is not None
            and current.tunnel_pid is not None
            and (port is None or port == current.local_port)
        ):
            healthy, _ = self.probe_local(job_id)
            if healthy:
                return TunnelAttachment(
                    job_id=job_id,
                    model_name=current.model_name,
                    local_port=current.local_port,
                    pid=current.tunnel_pid,
                    reused=True,
                ), None

        # Resolve readiness before replacing an unhealthy tunnel for this job.
        remote_host, remote_port = self._resolve_endpoint(job_id)
        if current.tunnel_pid is not None:
            self._close_locked(job_id)

        local_port = self._available_port(port)
        command = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=30",
            "-N",
            "-L",
            f"127.0.0.1:{local_port}:{remote_host}:{remote_port}",
            self.config.launch_target,
        ]
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL if background else None,
            stdout=subprocess.DEVNULL if background else None,
            stderr=subprocess.DEVNULL if background else None,
            start_new_session=background,
        )
        try:
            self._wait_until_bound(process, local_port)
            self.state.update(job_id, local_port=local_port, tunnel_pid=process.pid)
        except BaseException:
            self._terminate(process)
            raise
        return TunnelAttachment(
            job_id=job_id,
            model_name=record.model_name,
            local_port=local_port,
            pid=process.pid,
        ), process

    def close(self, job_id: str) -> bool:
        """Close an owned tunnel without touching Slurm; return whether it was live."""
        with self.state.tunnel_locked(job_id):
            return self._close_locked(job_id)

    def _close_locked(self, job_id: str) -> bool:
        """Close the current tunnel while holding its lifecycle lock."""
        record = self.state.load_optional(job_id)
        if record is None:
            return False
        if record.tunnel_pid is None:
            return False
        owned = self._owns_tunnel(record.tunnel_pid, record.local_port)
        try:
            if owned:
                os.kill(record.tunnel_pid, signal.SIGTERM)
                if record.local_port is not None:
                    deadline = time.monotonic() + 2
                    while time.monotonic() < deadline and not self.port_available(
                        record.local_port
                    ):
                        time.sleep(0.05)
        except ProcessLookupError:
            owned = False
        self.state.update(job_id, local_port=None, tunnel_pid=None)
        return owned

    def close_all(self) -> list[str]:
        """Close all live managed tunnels and return their job IDs."""
        closed: list[str] = []
        for record in self._active_records():
            self.close(record.job_id)
            closed.append(record.job_id)
        return closed

    def statuses(self) -> list[TunnelStatus]:
        """Return reconciled tunnel process and local endpoint health."""
        statuses: list[TunnelStatus] = []
        for record in self._active_records():
            assert record.local_port is not None
            assert record.tunnel_pid is not None
            healthy, models = self.probe_local(record.job_id)
            statuses.append(
                TunnelStatus(
                    job_id=record.job_id,
                    model_name=record.model_name,
                    local_port=record.local_port,
                    pid=record.tunnel_pid,
                    healthy=healthy,
                    served_models=tuple(models),
                )
            )
        return statuses

    def reconcile(self, job_id: str) -> None:
        """Clear stale tunnel metadata without signalling an unrelated process."""
        with self.state.tunnel_locked(job_id):
            self._reconcile_locked(job_id)

    def _reconcile_locked(self, job_id: str) -> None:
        """Reconcile state while holding the job's lifecycle lock."""
        record = self.state.load_optional(job_id)
        if record is None or record.tunnel_pid is None:
            return
        if not self._owns_tunnel(record.tunnel_pid, record.local_port):
            self.state.update(job_id, local_port=None, tunnel_pid=None)

    def _owns_tunnel(self, pid: int, port: int | None) -> bool:
        if port is None:
            return False
        command = subprocess.run(
            ["ps", "-ww", "-o", "args=", "-p", str(pid)],
            capture_output=True,
            text=True,
            check=False,
        ).stdout
        try:
            argv = shlex.split(command)
        except ValueError:
            return False
        expected_forward = f"127.0.0.1:{port}:"
        return bool(
            argv
            and Path(argv[0]).name == "ssh"
            and self.config.launch_target in argv
            and any(expected_forward in argument for argument in argv)
        )

    def probe_local(self, job_id: str) -> tuple[bool, list[str]]:
        """Probe local health and served model IDs, respecting API authentication."""
        record = self.state.load(job_id)
        if record.local_port is None:
            return False, []
        base = f"http://127.0.0.1:{record.local_port}"
        headers: dict[str, str] = {}
        api_key = os.getenv("VEC_INF_API_KEY")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            with request.urlopen(f"{base}/health", timeout=3) as response:
                healthy = response.status == 200
        except Exception:
            return False, []
        if not healthy:
            return False, []

        try:
            with request.urlopen(
                request.Request(f"{base}/v1/models", headers=headers), timeout=3
            ) as response:
                payload = json.load(response)
            names = [
                str(item["id"]) for item in payload.get("data", []) if item.get("id")
            ]
            return True, names
        except Exception:
            # Authentication may be unavailable in this shell even though the
            # tunnel and server are healthy. Model discovery is optional here.
            return True, []
