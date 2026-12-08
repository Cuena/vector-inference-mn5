"""Safe source synchronization and remote environment setup."""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from vec_inf.mn5.config import MN5Config, find_repo_root
from vec_inf.mn5.remote import CommandError, RemoteRunner, run_local


CHECKOUT_MARKER = ".vec-inf-mn5-checkout"
FINGERPRINT_FILE = ".vec-inf-mn5-source"
ENVIRONMENT_FINGERPRINT_FILE = ".vec-inf-mn5-environment"
# Keep deployment and its fingerprint focused on files used on MN5. README.md
# remains required by package metadata; research notes and results stay local.
DEPLOYMENT_PATHS = (
    "vec_inf/",
    "patches/",
    "compilation_configs/",
    "containers/",
    "scripts/",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    ".gitignore",
)


def deployment_file(relative: str) -> bool:
    """Return whether a repository path belongs to the remote deployment."""
    return any(
        relative.startswith(path) if path.endswith("/") else relative == path
        for path in DEPLOYMENT_PATHS
    )


def source_fingerprint(repo_root: Path) -> str:
    """Hash tracked and unignored deployment files, excluding research records."""
    completed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=repo_root,
        capture_output=True,
        check=True,
    )
    digest = hashlib.sha256()
    for raw_name in sorted(completed.stdout.split(b"\0")):
        if not raw_name:
            continue
        relative = raw_name.decode("utf-8", errors="surrogateescape")
        if not deployment_file(relative):
            continue
        path = repo_root / relative
        if not path.is_file():
            continue
        digest.update(relative.encode("utf-8", errors="surrogateescape"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def environment_fingerprint(repo_root: Path) -> str:
    """Hash the files that define the remote launcher environment."""
    digest = hashlib.sha256()
    for relative in ("pyproject.toml", "uv.lock"):
        path = repo_root / relative
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass(frozen=True)
class SyncResult:
    """Result of synchronizing a local checkout to MN5."""

    fingerprint: str
    checkout: str
    environment_updated: bool


class RepositorySync:
    """Synchronize this checkout and its locked CLI environment to MN5."""

    def __init__(
        self,
        config: MN5Config,
        remote: RemoteRunner | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self.config = config
        self.remote = remote or RemoteRunner(config)
        self.repo_root = repo_root or find_repo_root()

    def local_fingerprint(self) -> str:
        """Return the fingerprint of the source about to be deployed."""
        return source_fingerprint(self.repo_root)

    def remote_fingerprint(self) -> str | None:
        """Read the deployed source fingerprint when present."""
        result = self.remote.transfer(
            ["cat", f"{self.config.checkout}/{FINGERPRINT_FILE}"], timeout=15
        )
        if result.returncode != 0:
            return None
        return result.stdout.strip() or None

    def synchronized(self) -> bool:
        """Return whether local and deployed sources match."""
        return self.remote_fingerprint() == self.local_fingerprint()

    def _environment_is_current(self, fingerprint: str) -> bool:
        check_script = f"""set -euo pipefail
checkout="$1"
test -x "$checkout/.venv/bin/python"
cat "$checkout/{ENVIRONMENT_FINGERPRINT_FILE}"
"""
        result = self.remote.script(
            self.config.transfer_target,
            check_script,
            [self.config.checkout],
            timeout=15,
        )
        return result.returncode == 0 and result.stdout.strip() == fingerprint

    def sync(self, progress: Callable[[str], None] | None = None) -> SyncResult:
        """Deploy source safely and run the locked remote environment sync."""
        report = progress or (lambda _message: None)
        fingerprint = self.local_fingerprint()
        dependency_fingerprint = environment_fingerprint(self.repo_root)

        def ensure_source_unchanged() -> None:
            if self.local_fingerprint() != fingerprint:
                raise CommandError(
                    "Local source changed during synchronization. Rerun "
                    "`vec-inf-mn5 sync` so MN5 receives one consistent version."
                )

        report(
            f"Checking remote checkout ownership on {self.config.remote_transfer_host}"
        )
        prepare_script = f"""set -euo pipefail
destination="$1"
marker="$destination/{CHECKOUT_MARKER}"
if [ -d "$destination" ] && [ ! -e "$marker" ] && [ -n "$(find "$destination" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    echo "Refusing to manage non-empty directory without $marker" >&2
    exit 3
fi
mkdir -p "$destination"
touch "$marker"
"""
        self.remote.script(
            self.config.transfer_target,
            prepare_script,
            [self.config.checkout],
            timeout=30,
        ).require_success("Could not prepare the remote checkout")

        report(
            f"Uploading source to {self.config.transfer_target}:{self.config.checkout}"
        )
        rsync = run_local(
            [
                "rsync",
                "-rlDz",
                "--delete-delay",
                "-e",
                "ssh -o BatchMode=yes",
                "--filter=:- .gitignore",
                "--exclude=.git",
                "--exclude=mn5.local.yaml",
                f"--exclude={CHECKOUT_MARKER}",
                f"--exclude={FINGERPRINT_FILE}",
                f"--exclude={ENVIRONMENT_FINGERPRINT_FILE}",
                *[
                    f"--include=/{path}***"
                    if path.endswith("/")
                    else f"--include=/{path}"
                    for path in DEPLOYMENT_PATHS
                ],
                "--exclude=/*",
                f"{self.repo_root}/",
                f"{self.config.transfer_target}:{self.config.checkout}/",
            ]
        )
        rsync.require_success("Repository synchronization failed")
        ensure_source_unchanged()

        environment_updated = not self._environment_is_current(dependency_fingerprint)
        if environment_updated:
            report(
                "Installing the remote launcher environment on "
                f"{self.config.remote_internet_host} "
                "(requires BSC VPN or on-site access; uv sync --frozen --no-dev)"
            )
            environment = self.remote.internet(
                [
                    "uv",
                    "sync",
                    "--frozen",
                    "--no-dev",
                    "--project",
                    self.config.checkout,
                ],
                timeout=1800,
            )
            environment.require_success(
                "Remote launcher environment update failed. Access to alogin4 "
                "requires the BSC VPN or an on-site connection"
            )
        else:
            report(
                "Remote launcher dependencies are unchanged; skipping "
                f"{self.config.remote_internet_host}"
            )

        ensure_source_unchanged()
        report(
            "Recording the source fingerprint and preparing the Slurm work directory"
        )
        record_script = f"""set -euo pipefail
printf '%s\\n' "$2" > "$1/{FINGERPRINT_FILE}"
printf '%s\\n' "$4" > "$1/{ENVIRONMENT_FINGERPRINT_FILE}"
mkdir -p "$3"
"""
        self.remote.script(
            self.config.transfer_target,
            record_script,
            [
                self.config.checkout,
                fingerprint,
                self.config.work_dir,
                dependency_fingerprint,
            ],
            timeout=30,
        ).require_success("Could not record the deployed source version")
        return SyncResult(
            fingerprint=fingerprint,
            checkout=self.config.checkout,
            environment_updated=environment_updated,
        )
