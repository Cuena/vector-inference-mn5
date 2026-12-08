"""Read-only local and remote diagnostics for the MN5 workflow."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from typing import Iterable

import yaml  # type: ignore[import-untyped]

from vec_inf.mn5.config import (
    ENVIRONMENT_CONFIG_PATH,
    EXPERIMENTAL_MODEL_CONFIG_PATH,
    MODEL_CONFIG_PATH,
    MN5Config,
)
from vec_inf.mn5.remote import CommandError, RemoteRunner
from vec_inf.mn5.sync import RepositorySync


@dataclass(frozen=True)
class Check:
    """One diagnostic result."""

    name: str
    ok: bool
    detail: str


class Doctor:
    """Run read-only validation of the local and MN5 environments."""

    def __init__(
        self,
        config: MN5Config,
        remote: RemoteRunner | None = None,
        repository: RepositorySync | None = None,
    ) -> None:
        self.config = config
        self.remote = remote or RemoteRunner(config)
        self.repository = repository or RepositorySync(config, self.remote)

    def _command_check(self, name: str) -> Check:
        location = shutil.which(name)
        return Check(f"local:{name}", location is not None, location or "not installed")

    def _ssh_check(self, label: str, target: str) -> Check:
        try:
            result = self.remote.run(target, ["true"], timeout=15)
        except CommandError as exc:
            return Check(f"ssh:{label}", False, str(exc))
        detail = (
            "reachable"
            if result.returncode == 0
            else (result.stderr.strip() or "failed")
        )
        return Check(f"ssh:{label}", result.returncode == 0, detail)

    def _launch_environment_checks(self, model_name: str | None) -> list[Check]:
        """Validate all user-specific launch paths in one SSH session."""
        default_image, weights = self._site_paths()
        image, model_weights_dir_name = self._model_paths(model_name, default_image)
        image_check_name = (
            f"remote:image:{model_name}" if model_name else "remote:default-image"
        )
        path_checks = [
            ("remote:checkout", "-e", self.config.checkout),
            ("remote:python", "-x", f"{self.config.remote_cli_venv}/bin/python"),
            ("remote:work-dir", "-e", self.config.work_dir),
            (image_check_name, "-e", image),
            ("remote:weights-root", "-e", weights),
        ]
        if model_name and model_weights_dir_name:
            path_checks.append(
                (
                    f"remote:model:{model_name}",
                    "-e",
                    f"{weights}/{model_weights_dir_name}",
                )
            )
        script = """set -u
account="$1"
shift
matches="$(sacctmgr --noheader --parsable2 show assoc user="$USER" account="$account" format=Account 2>/dev/null || true)"
if [ -n "$matches" ]; then
    printf 'remote:slurm-account\t1\t%s\n' "$account"
else
    printf 'remote:slurm-account\t0\taccount %s not found\n' "$account"
fi
while [ "$#" -ge 3 ]; do
    name="$1"
    operator="$2"
    path="$3"
    shift 3
    if test "$operator" "$path"; then
        printf '%s\t1\t%s\n' "$name" "$path"
    else
        printf '%s\t0\t%s\n' "$name" "$path"
    fi
done
"""
        args = [self.config.account]
        for name, operator, path in path_checks:
            args.extend([name, operator, path])
        try:
            result = self.remote.script(
                self.config.launch_target, script, args, timeout=30
            )
        except CommandError as exc:
            return [Check("remote:launch-environment", False, str(exc))]
        if result.returncode != 0:
            detail = result.stderr.strip() or "diagnostic command failed"
            return [Check("remote:launch-environment", False, detail)]
        checks: list[Check] = []
        for line in result.stdout.splitlines():
            name, separator, remainder = line.partition("\t")
            state, detail_separator, detail = remainder.partition("\t")
            if not separator or not detail_separator:
                continue
            checks.append(Check(name, state == "1", detail))
        if len(checks) != len(path_checks) + 1:
            return [
                Check(
                    "remote:launch-environment",
                    False,
                    "diagnostic command returned incomplete output",
                )
            ]
        return checks

    @staticmethod
    def _site_paths() -> tuple[str, str]:
        payload = yaml.safe_load(ENVIRONMENT_CONFIG_PATH.read_text(encoding="utf-8"))
        default_args = payload["default_args"]
        paths = payload["paths"]
        image = str(paths["vllm_image_path"])
        weights = str(default_args["model_weights_parent_dir"])
        return image, weights

    @staticmethod
    def _model_paths(
        model_name: str | None, default_image: str
    ) -> tuple[str, str | None]:
        """Resolve a selected model's image and weights-directory overrides."""
        if not model_name:
            return default_image, None
        payload = yaml.safe_load(MODEL_CONFIG_PATH.read_text(encoding="utf-8")) or {}
        model = payload.get("models", {}).get(model_name)
        if model is None:
            candidates = (
                yaml.safe_load(EXPERIMENTAL_MODEL_CONFIG_PATH.read_text()) or {}
            )
            model = candidates.get("models", {}).get(model_name, {})
        image = str(model.get("image_path") or default_image)
        weights_dir_name = str(model.get("model_weights_dir_name") or model_name)
        return image, weights_dir_name

    def run(self, model_name: str | None = None) -> list[Check]:
        """Execute all diagnostics, optionally validating one model's weights."""
        checks = [self._command_check("ssh"), self._command_check("rsync")]
        checks.extend(
            [
                self._ssh_check("launch", self.config.launch_target),
                self._ssh_check("transfer", self.config.transfer_target),
            ]
        )
        if all(check.ok for check in checks[-2:]):
            checks.extend(self._launch_environment_checks(model_name))
            try:
                synchronized = self.repository.synchronized()
            except Exception as exc:
                checks.append(Check("source:fingerprint", False, str(exc)))
            else:
                checks.append(
                    Check(
                        "source:fingerprint",
                        synchronized,
                        "local and remote match"
                        if synchronized
                        else "run `vec-inf-mn5 sync`",
                    )
                )
        return checks


def checks_ok(checks: Iterable[Check]) -> bool:
    """Return whether every diagnostic succeeded."""
    return all(check.ok for check in checks)
