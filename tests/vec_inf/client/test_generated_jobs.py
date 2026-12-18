"""Execute generated serving and benchmark jobs with offline scheduler stubs."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.vec_inf.benchmark.test_submission_cli import request_payload
from vec_inf.benchmark.submit import submit
from vec_inf.client._helper import ModelLauncher
from vec_inf.client._slurm_script_generator import SlurmScriptGenerator
from vec_inf.client._slurm_vars import CONTAINER_MODULE_NAME, IMAGE_PATH
from vec_inf.client._utils import get_base_url, load_config
from vec_inf.client.config import ModelConfig


CATALOG_DIR = Path(__file__).resolve().parents[3] / "vec_inf/config/marenostrum5"
FLAGS = {
    "--trust-remote-code": True,
    "--disable-log-stats": False,
    "--no-enable-prefix-caching": True,
}
ENV = {
    "NCCL_DEBUG_SUBSYS": "INIT,ENV",
    "LABEL": 'cache with spaces, a "quote" and `literal`',
    "HUMMING_CACHE_DIR": "/tmp/humming-$SLURM_JOB_ID",
}


@pytest.fixture
def job_stubs(tmp_path, monkeypatch):
    """Provide deterministic local commands and a clean container environment."""
    commands = tmp_path / "bin"
    commands.mkdir()
    monkeypatch.setenv("PATH", f"{commands}:/usr/bin:/bin")
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-2]")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "2")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    monkeypatch.delenv("VEC_INF_API_KEY", raising=False)

    def stub(name, source, interpreter="/bin/bash"):
        cmd = commands / name
        cmd.write_text(f"#!{interpreter}\n{source}\n")
        cmd.chmod(0o755)
        return cmd

    stub("module", "exit 0")
    stub("hostname", "echo 127.0.0.1")
    stub("scontrol", 'printf "%s\\n" node1 node2')
    stub(
        "srun",
        'while [[ "$1" == -* ]]; do if [[ "$1" == -w ]]; then shift; fi; shift; done\nexec "$@"',
    )
    stub("sleep", "/bin/sleep 0.02")
    stub(
        CONTAINER_MODULE_NAME,
        """
import json, os, sys
from pathlib import Path
assert sys.argv[1:6] == ["exec", "--nv", "--cleanenv", "--no-eval", "--containall"], sys.argv
environment = {"PATH": os.environ["PATH"]}
for prefix in ("SINGULARITYENV_", "APPTAINERENV_"):
    environment.update({k[len(prefix):]: v for k, v in os.environ.items() if k.startswith(prefix)})
with Path(__file__).with_name("images.jsonl").open("a") as output:
    output.write(json.dumps(sys.argv[6]) + "\\n")
os.execvpe(sys.argv[7], sys.argv[7:], environment)
""",
        sys.executable,
    )
    capture = """
import json, os, sys
from pathlib import Path
path = Path(__file__).with_name(Path(sys.argv[0]).name + ".jsonl")
names = ("NCCL_DEBUG_SUBSYS", "LABEL", "HUMMING_CACHE_DIR", "VEC_INF_API_KEY", "VIRTUAL_ENV")
environment = {name: os.environ[name] for name in names if name in os.environ}
with path.open("a") as output:
    output.write(json.dumps({"argv": sys.argv[1:], "env": environment}) + "\\n")
"""
    for name in ("ray", "vllm", "python3.12"):
        stub(name, capture, sys.executable)
    stub(
        "sbatch",
        """
import json, os, shlex, subprocess, sys
from pathlib import Path
script = Path(sys.argv[1])
metadata = script.with_name("serving-config.json")
config = json.loads(metadata.read_text())
job_id = config["account"].split("-")[-1]
settings = dict(shlex.split(line)[1].split("=", 1) for line in script.read_text().splitlines()
                if line.startswith(("#SBATCH --output=", "#SBATCH --error=")))
paths = [Path(settings[flag].replace("%j", job_id)) for flag in ("--output", "--error")]
assert all(path.parent.is_dir() for path in paths)
assert config["model_name"] == "test-profile"
assert config["json_file"] == str(metadata)
assert "server_address" not in config
env = {**os.environ, "SLURM_JOB_ID": job_id}
with paths[0].open("w") as out, paths[1].open("w") as err:
    subprocess.run(["bash", str(script)], env=env, stdout=out, stderr=err, check=True, timeout=8)
assert json.loads(metadata.read_text())["server_address"]
print(f"Submitted batch job {job_id}")
""",
        sys.executable,
    )
    (tmp_path / "find_port.sh").write_text('find_available_port() { echo "$2"; }\n')
    return commands


def _model(tmp_path, num_nodes=1, **overrides):
    options = {
        "model_name": "test-profile",
        "model_family": "test",
        "model_type": "LLM",
        "vocab_size": 1000,
        "gpus_per_node": 1,
        "num_nodes": num_nodes,
        "venv": CONTAINER_MODULE_NAME,
        "work_dir": str(tmp_path),
        "log_dir": tmp_path / "my logs",
        "account": "test-42",
        "model_weights_parent_dir": Path("/weights"),
        "image_path": "/explicit image.sif",
        "vllm_args": {"--tensor-parallel-size": num_nodes, **FLAGS},
        "env": ENV,
    }
    return ModelConfig(**{**options, **overrides})


def _capture(commands, name):
    return [
        json.loads(line)
        for line in (commands / f"{name}.jsonl").read_text().splitlines()
    ]


def _execute_job(source, params, root):
    root.mkdir(parents=True, exist_ok=True)
    metadata = root / "serving-config.json"
    metadata.write_text(json.dumps(params))
    script = root / "launch.sbatch"
    script.write_text(source)
    result = subprocess.run(
        ["bash", str(script)], text=True, capture_output=True, timeout=10, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(metadata.read_text())


def _stage_benchmark_runner(params):
    root = Path(params["benchmark"]["run_dir"])
    root.mkdir(parents=True)
    Path(params["benchmark"]["runner_path"]).write_text(
        "import os, sys\n"
        "args = sys.argv[sys.argv.index('--') + 1:]\n"
        "os.execvp(args[0], args)\n"
    )
    return root


@pytest.mark.parametrize(
    ("nodes", "benchmark"), [(1, False), (2, False), (1, True), (2, True)]
)
@pytest.mark.parametrize("key", [None, "dummy key with 'quotes', $HOME and `dollars`"])
def test_vllm_argv_and_container_env(
    job_stubs, tmp_path, monkeypatch, nodes, benchmark, key
):
    """The actual server sees optional authentication, flags and intact env values."""
    vllm_args = {"--tensor-parallel-size": nodes, **FLAGS}
    if benchmark:
        vllm_args["--disable-log-stats"] = True
    model = _model(tmp_path, nodes, vllm_args=vllm_args)
    monkeypatch.setattr(
        "vec_inf.client._helper.utils.load_config", lambda *a, **k: [model]
    )
    monkeypatch.setattr("vec_inf.client._resolution.SRC_DIR", str(tmp_path))
    if key is not None:
        monkeypatch.setenv("VEC_INF_API_KEY", key)
    if benchmark:
        payload = request_payload(tmp_path)
        payload["overrides"]["vllm_args"].update(FLAGS)
        result = submit(payload)
        params, source = result["config"], result["sbatch_script"]
        root = _stage_benchmark_runner(params)
    else:
        result = ModelLauncher("test-profile", {}).preview_launch()
        params, source = result["config"], result["sbatch_script"]
        root = Path(params["log_dir"])
    metadata = _execute_job(source, params, root)
    assert metadata["slurm_job_id"] == "42"
    assert metadata["server_address"] == "http://127.0.0.1:8080/v1"

    (server,) = _capture(job_stubs, "vllm")
    args = server["argv"]
    assert args[:2] == ["serve", "/weights/test-profile"]
    assert "--trust-remote-code" in args
    assert "--disable-log-stats" not in args
    assert "--no-enable-prefix-caching" in args
    if key is None:
        assert "--api-key" not in args
    else:
        assert args[args.index("--api-key") + 1] == key
        for generated in tmp_path.rglob("*"):
            if generated.suffix in (".sbatch", ".sh", ".json"):
                assert key not in generated.read_text()
    expected_env = {**ENV, "HUMMING_CACHE_DIR": "/tmp/humming-42"}
    assert {name: server["env"][name] for name in ENV} == expected_env
    if nodes > 1:
        head, worker = _capture(job_stubs, "ray")
        assert "--head" in head["argv"]
        assert "--block" in worker["argv"]
        assert {name: worker["env"][name] for name in ENV} == expected_env
        assert "VEC_INF_API_KEY" not in worker["env"]


def test_synchronous_same_model_submissions(job_stubs, tmp_path, monkeypatch):
    """Each simultaneous sbatch can start immediately using its own files."""
    model = _model(tmp_path)
    monkeypatch.setattr(
        "vec_inf.client._helper.utils.load_config", lambda *a, **k: [model]
    )
    monkeypatch.setattr("vec_inf.client._resolution.SRC_DIR", str(tmp_path))

    def launch(job_id):
        return ModelLauncher("test-profile", {"account": f"test-{job_id}"}).launch()

    with (
        patch("vec_inf.client._slurm_script_generator.datetime") as fixed_clock,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        fixed_clock.now.return_value.strftime.return_value = "20240101_120000"
        first, second = pool.map(launch, ("42", "43"))

    assert first.config["log_dir"] != second.config["log_dir"]
    for response, job_id in ((first, "42"), (second, "43")):
        root = Path(response.config["log_dir"])
        assert response.slurm_job_id == job_id
        assert (
            f"#SBATCH --account=test-{job_id}" in (root / "launch.sbatch").read_text()
        )
        assert (root / f"test-profile.{job_id}.out").is_file()
        assert (root / f"test-profile.{job_id}.err").is_file()
        assert (
            json.loads(Path(response.config["json_file"]).read_text())["slurm_job_id"]
            == job_id
        )
        assert (
            get_base_url("test-profile", job_id, str(root))
            == "http://127.0.0.1:8080/v1"
        )


@pytest.mark.parametrize("container", [True, False])
def test_multinode_sglang_executes_with_selected_runtime(
    job_stubs, tmp_path, monkeypatch, container
):
    """Each node uses the override or the activated venv when the site image is null."""
    monkeypatch.setitem(IMAGE_PATH, "sglang", None)
    monkeypatch.setattr("vec_inf.client._resolution.SRC_DIR", str(tmp_path))
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/activate").write_text("export VIRTUAL_ENV=" + str(venv))
    model = _model(
        tmp_path,
        2,
        engine="sglang",
        vllm_args={},
        sglang_args={"--tensor-parallel-size": 2, **FLAGS},
        venv=CONTAINER_MODULE_NAME if container else str(venv),
        image_path="/explicit image.sif" if container else None,
    )
    monkeypatch.setattr(
        "vec_inf.client._helper.utils.load_config", lambda *a, **k: [model]
    )
    preview = ModelLauncher("test-profile", {}).preview_launch()
    params = preview["config"]
    metadata = _execute_job(preview["sbatch_script"], params, Path(params["log_dir"]))
    assert metadata["server_address"] == "http://node1:8080/v1"
    launches = _capture(job_stubs, "python3.12")
    assert len(launches) == 2
    ranks = set()
    for launch in launches:
        args = launch["argv"]
        assert args[:2] == ["-m", "sglang.launch_server"]
        ranks.add(args[args.index("--node-rank") + 1])
        assert "--trust-remote-code" in args
        assert "--disable-log-stats" not in args
        assert "--no-enable-prefix-caching" in args
    assert ranks == {"0", "1"}
    if container:
        assert _capture(job_stubs, "images") == ["/explicit image.sif"] * 2
        with pytest.raises(ValueError, match="explicit image_path"):
            SlurmScriptGenerator({**params, "image_path": None})
    else:
        assert not (job_stubs / "images.jsonl").exists()
        assert all(launch["env"]["VIRTUAL_ENV"] == str(venv) for launch in launches)


@pytest.mark.parametrize("benchmark", [False, True])
def test_qwen_recipe_omits_disabled_log_stats(
    job_stubs, tmp_path, monkeypatch, benchmark
):
    """Use the experimental recipe through both serving and benchmark preparation."""
    monkeypatch.setattr("vec_inf.client._resolution.SRC_DIR", str(tmp_path))
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    if benchmark:
        payload = request_payload(tmp_path)
        payload.update(model_name="Qwen3.5-27B", experimental=True)
        payload["overrides"] = {}
        result = submit(payload)
        root = _stage_benchmark_runner(result["config"])
    else:
        result = ModelLauncher(
            "Qwen3.5-27B",
            {
                "account": "test",
                "work_dir": str(tmp_path),
                "log_dir": str(tmp_path / "qwen-logs"),
                "config": str(CATALOG_DIR / "experimental-models.yaml"),
            },
        ).preview_launch()
        root = Path(result["config"]["log_dir"])
    params = result["config"]
    assert params["engine_args"]["--disable-log-stats"] is False
    _execute_job(result["sbatch_script"], params, root)
    (server,) = _capture(job_stubs, "vllm")
    assert "--disable-log-stats" not in server["argv"]


@pytest.mark.parametrize("catalog", ["models.yaml", "experimental-models.yaml"])
def test_profile_scripts_pass_bash_syntax(catalog, tmp_path, monkeypatch):
    """Check all generated profile scripts without starting a job."""
    path = str(CATALOG_DIR / catalog)
    profiles = load_config(config_path=path)
    assert profiles
    monkeypatch.setattr(
        "vec_inf.client._helper.utils.load_config", lambda *a, **k: profiles
    )
    for model in profiles:
        preview = ModelLauncher(
            model.model_name,
            {"account": "test", "work_dir": str(tmp_path), "config": path},
        ).preview_launch()
        result = subprocess.run(
            ["bash", "-n"],
            input=preview["sbatch_script"],
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, f"{model.model_name}: {result.stderr}"
