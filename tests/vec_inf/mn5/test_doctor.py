"""Tests for concise, launch-focused MN5 diagnostics."""

from vec_inf.mn5.config import MN5Config
from vec_inf.mn5.doctor import Doctor
from vec_inf.mn5.remote import CommandResult


class FakeRemote:
    """Successful remote runner that records directly contacted targets."""

    def __init__(self) -> None:
        self.targets: list[str] = []

    def run(self, target, command, timeout=None):
        """Record an SSH connectivity check."""
        self.targets.append(target)
        return CommandResult(("ssh", target), 0, "", "")

    def script(self, target, script, args=None, timeout=None):
        """Return successful batched launch diagnostics."""
        self.targets.append(target)
        output = "\n".join(
            ["remote:slurm-account\t1\tbsc70"]
            + [
                f"{name}\t1\t{path}"
                for name, _operator, path in zip(
                    args[1::3], args[2::3], args[3::3], strict=True
                )
            ]
        )
        return CommandResult(("ssh", target), 0, f"{output}\n", "")


class FakeRepository:
    """Repository whose deployed source matches locally."""

    def synchronized(self) -> bool:
        """Report matching source."""
        return True


def test_doctor_omits_install_host_and_fixed_cluster_tools() -> None:
    """Normal diagnostics stay concise and do not require alogin4."""
    config = MN5Config(remote_user="alice")
    remote = FakeRemote()
    doctor = Doctor(  # type: ignore[arg-type]
        config,
        remote=remote,
        repository=FakeRepository(),
    )

    checks = doctor.run("Qwen3-VL-30B-A3B-Instruct")
    names = {check.name for check in checks}

    assert config.internet_target not in remote.targets
    assert names.isdisjoint(
        {
            "ssh:internet",
            "remote:sbatch",
            "remote:squeue",
            "remote:sacct",
            "remote:scancel",
            "remote:singularity",
            "remote:uv",
        }
    )
    assert "remote:slurm-account" in names
    assert "remote:python" in names
    image_check = next(
        check
        for check in checks
        if check.name == "remote:image:Qwen3-VL-30B-A3B-Instruct"
    )
    assert image_check.detail.endswith("vllm_openai_0.20.1-cu129-deepgemm.sif")
    assert remote.targets.count(config.launch_target) == 2
    assert remote.targets.count(config.transfer_target) == 1



def test_doctor_uses_model_weights_directory_override() -> None:
    """A launch-profile alias should validate the checkpoint it actually uses."""
    config = MN5Config(remote_user="alice")
    remote = FakeRemote()
    doctor = Doctor(  # type: ignore[arg-type]
        config,
        remote=remote,
        repository=FakeRepository(),
    )

    checks = doctor.run("DeepSeek-V4-Flash-0731-v0260-patched")
    model_check = next(
        check
        for check in checks
        if check.name == "remote:model:DeepSeek-V4-Flash-0731-v0260-patched"
    )

    assert model_check.detail.endswith("/DeepSeek-V4-Flash-0731")
