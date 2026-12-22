"""Class for generating Slurm scripts to run inference servers.

This module provides functionality to generate Slurm scripts for running inference
servers in both single-node and multi-node configurations.
"""

import re
import shlex
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from vec_inf.client._client_vars import SERVING_CONFIG_FILENAME, SLURM_JOB_CONFIG_ARGS
from vec_inf.client._slurm_templates import (
    BATCH_MODEL_LAUNCH_SCRIPT_TEMPLATE,
    BATCH_SLURM_SCRIPT_TEMPLATE,
    SLURM_SCRIPT_TEMPLATE,
)
from vec_inf.client._slurm_vars import (
    CONTAINER_MODULE_NAME,
    IMAGE_PATH,
)


VLLM_API_KEY_ARG = (
    '    ${VEC_INF_API_KEY:+--api-key} ${VEC_INF_API_KEY:+"$VEC_INF_API_KEY"} \\'
)
CONTAINER_API_KEY_EXPORTS = (
    'export SINGULARITYENV_VEC_INF_API_KEY="${VEC_INF_API_KEY:-}"',
    'export APPTAINERENV_VEC_INF_API_KEY="${VEC_INF_API_KEY:-}"',
)


def _engine_arg_lines(args: dict[str, Any], indent: str = "    ") -> list[str]:
    """Render a boolean true as a bare flag and omit a boolean false."""
    return [
        indent + shlex.join([arg] if value is True else [arg, str(value)]) + " \\"
        for arg, value in args.items()
        if value is not False
    ]


class SlurmScriptGenerator:
    """A class to generate Slurm scripts for running inference servers.

    This class handles the generation of Slurm scripts for both single-node and
    multi-node configurations, supporting different virtualization environments
    (venv or singularity/apptainer).

    Parameters
    ----------
        params : dict[str, Any]
            Configuration parameters for the Slurm script.
    """

    def __init__(self, params: dict[str, Any]):
        self.params = params
        self.engine = params.get("engine", "vllm")
        self.is_multinode = int(self.params["num_nodes"]) > 1
        self.use_container = self.params["venv"] == CONTAINER_MODULE_NAME
        self.image_path = params.get("image_path") or IMAGE_PATH[self.engine]
        if self.use_container and not self.image_path:
            raise ValueError(
                f"An explicit image_path is required for {self.engine} containers"
            )
        self.additional_binds = (
            f",{self.params['bind']}" if self.params.get("bind") else ""
        )
        model_weights_dir_name = str(
            self.params.get("model_weights_dir_name") or self.params["model_name"]
        )
        self.model_weights_path = str(
            Path(self.params["model_weights_parent_dir"], model_weights_dir_name)
        )
        self.env_str = self._generate_env_str()

    def _container_command(self) -> str:
        """Render the already resolved container image for every serving step."""
        return SLURM_SCRIPT_TEMPLATE["container_command"].format(
            image_path=shlex.quote(str(self.image_path))
        )

    def _container_env_reset_lines(self) -> list[str]:
        if not self.use_container:
            return []
        return [
            "unset LD_PRELOAD",
            "unset SINGULARITYENV_LD_PRELOAD",
            "unset APPTAINERENV_LD_PRELOAD",
            "unset SINGULARITYENV_LD_LIBRARY_PATH",
            "unset APPTAINERENV_LD_LIBRARY_PATH",
        ]

    def _generate_env_str(self) -> str:
        """Render exports that keep values intact after batch-shell expansion."""
        env_dict = dict(self.params.get("env") or {})
        if not env_dict:
            return ""

        prefixes = ("",)
        if self.use_container:
            prefixes = ("SINGULARITYENV_", "APPTAINERENV_")
            container_defaults = (
                ("VLLM_HOST_IP", "${VLLM_HOST_IP:-}"),
                ("HOST_IP", "${HOST_IP:-}"),
                ("RAY_ADDRESS", "${RAY_ADDRESS:-}"),
                ("RAY_NODE_IP_ADDRESS", "${RAY_NODE_IP_ADDRESS:-}"),
                ("RAY_OVERRIDE_NODE_IP_ADDRESS", "${RAY_OVERRIDE_NODE_IP_ADDRESS:-}"),
                ("NCCL_IB_DISABLE", "${NCCL_IB_DISABLE:-}"),
                ("NCCL_IB_GID_INDEX", "${NCCL_IB_GID_INDEX:-}"),
                ("NCCL_DEBUG", "INFO"),
            )
            env_dict = {**dict(container_defaults), **env_dict}
        export_lines = []
        for key, value in env_dict.items():
            if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", key):
                raise ValueError(f"Invalid environment variable name: {key!r}")
            # Keep parameter expansion in paths such as /tmp/cache-$SLURM_JOB_ID.
            quoted = (
                str(value).replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`")
            )
            export_lines.extend(
                f'export {prefix}{key}="{quoted}"' for prefix in prefixes
            )
        return "\n".join(export_lines)

    def _unset_env_lines(self) -> list[str]:
        """Generate shell `unset` commands for configured environment variables."""
        raw_unset_vars = self.params.get("unset_env_vars")
        if not raw_unset_vars:
            return []

        if isinstance(raw_unset_vars, str):
            candidates = [raw_unset_vars]
        elif isinstance(raw_unset_vars, list):
            candidates = raw_unset_vars
        else:
            return []

        unset_lines: list[str] = []
        for candidate in candidates:
            var_name = str(candidate).strip()
            if not var_name:
                continue
            if var_name[0].isdigit():
                continue
            if not all(ch.isalnum() or ch == "_" for ch in var_name):
                continue
            unset_lines.append(f"unset {var_name}")

        return unset_lines

    def _generate_script_content(self) -> str:
        """Generate the complete Slurm script content.

        Returns
        -------
        str
            The complete Slurm script as a string.
        """
        script_content = []
        script_content.append(self._generate_shebang())
        if self.params.get("benchmark"):
            if self.engine != "vllm" or (self.is_multinode and not self.use_container):
                raise ValueError(
                    "Benchmarks require vLLM; multinode benchmarks require a container"
                )
            script_content.append(
                "\n".join(
                    [
                        "set -eo pipefail",
                        "benchmark_cleanup() {",
                        "    result=$?",
                        "    trap - EXIT",
                        '    for pid in $(jobs -pr); do kill -TERM "$pid" 2>/dev/null || true; done',
                        '    exit "$result"',
                        "}",
                        "trap benchmark_cleanup EXIT",
                        "trap 'exit 143' TERM",
                        "trap 'exit 130' INT",
                    ]
                )
            )
        script_content.append(self._generate_server_setup())
        script_content.append(self._generate_launch_cmd())
        return "\n".join(script_content)

    def _generate_shebang(self) -> str:
        """Generate the Slurm script shebang with job specifications.

        Returns
        -------
        str
            Slurm shebang containing job specifications.
        """
        shebang = [SLURM_SCRIPT_TEMPLATE["shebang"]["base"]]
        for arg, value in SLURM_JOB_CONFIG_ARGS.items():
            if self.params.get(value):
                argument = str(self.params[value])
                if value in ("out_file", "err_file"):
                    argument = shlex.quote(argument)
                shebang.append(f"#SBATCH --{arg}={argument}")
            if value == "model_name":
                shebang[-1] += "-vec-inf"
        if self.is_multinode:
            shebang += SLURM_SCRIPT_TEMPLATE["shebang"]["multinode"]

        # Provide sensible defaults for task layout, while still allowing overrides.
        if (
            self.is_multinode
            and not self.params.get("ntasks")
            and not self.params.get("ntasks_per_node")
        ):
            shebang.append("#SBATCH --ntasks-per-node=1")
        elif (
            not self.is_multinode
            and not self.params.get("ntasks")
            and not self.params.get("ntasks_per_node")
        ):
            shebang.append("#SBATCH --ntasks=1")

        return "\n".join(shebang)

    def _generate_server_setup(self) -> str:
        """Generate the server initialization script.

        Creates the script section that handles server setup, including Ray
        initialization for multi-node setups and port configuration.

        Returns
        -------
        str
            Server initialization script content.
        """
        server_script = ["\n"]
        unset_env_lines = self._unset_env_lines()

        if self.use_container:
            work_dir = str(self.params.get("work_dir", str(Path.home())))
            server_script.append("\n".join(SLURM_SCRIPT_TEMPLATE["container_setup"]))
            container_env_reset = self._container_env_reset_lines()
            if container_env_reset:
                server_script.append("\n".join(container_env_reset))
            if unset_env_lines:
                server_script.append("\n".join(unset_env_lines))
            # Ensure bind source exists on each compute node before container launch.
            server_script.append(f'mkdir -p "{work_dir}/.vec-inf-cache"')
            server_script.append(
                SLURM_SCRIPT_TEMPLATE["bind_path"].format(
                    work_dir=work_dir,
                    model_weights_path=self.model_weights_path,
                    additional_binds=self.additional_binds,
                )
            )
        else:
            server_script.append(
                SLURM_SCRIPT_TEMPLATE["activate_venv"].format(venv=self.params["venv"])
            )
            if unset_env_lines:
                server_script.append("\n".join(unset_env_lines))
            server_script.append(self.env_str)
        server_script.append(
            SLURM_SCRIPT_TEMPLATE["imports"].format(src_dir=self.params["src_dir"])
        )

        if self.is_multinode and self.engine == "vllm":
            template_key: Literal["multinode_vllm_common", "multinode_vllm"] = (
                "multinode_vllm_common" if self.use_container else "multinode_vllm"
            )
            server_setup_str = "\n".join(
                SLURM_SCRIPT_TEMPLATE["server_setup"][template_key]
            ).format(gpus_per_node=self.params["gpus_per_node"])
        elif self.is_multinode and self.engine == "sglang":
            server_setup_str = "\n".join(
                SLURM_SCRIPT_TEMPLATE["server_setup"]["multinode_sglang"]
            )
        else:
            server_setup_str = "\n".join(
                SLURM_SCRIPT_TEMPLATE["server_setup"]["single_node"]
            )
        server_script.append(server_setup_str)
        if self.use_container and self.env_str:
            server_script.append(self.env_str)
        server_script.append("\n".join(SLURM_SCRIPT_TEMPLATE["find_server_port"]))
        server_script.append(self._write_serving_config())
        return "\n".join(server_script)

    def _write_serving_config(self) -> str:
        """Publish the job ID and endpoint to pre-staged metadata."""
        if benchmark := self.params.get("benchmark"):
            path = benchmark["config_path"]
        else:
            path = self.params.get("json_file") or str(
                Path(self.params["log_dir"]) / SERVING_CONFIG_FILENAME
            )
        return "\n".join(
            ["json_path=" + shlex.quote(path), *SLURM_SCRIPT_TEMPLATE["write_to_json"]]
        )

    def _benchmark_command_lines(self, server_lines: list[str]) -> list[str]:
        """Own the server and client in the same step/container allocation."""
        benchmark = self.params["benchmark"]
        arguments = [
            "python3",
            benchmark["runner_path"],
            "--request",
            benchmark["request_path"],
            "--config",
            benchmark["config_path"],
            "--output",
            benchmark["results_dir"],
        ]
        return [
            shlex.join(arguments) + " \\",
            '    --base-url "http://${head_node_ip}:${server_port_number}" \\',
            "    -- \\",
            *server_lines,
        ]

    def _generate_launch_cmd(self) -> str:
        """Generate the inference server launch command.

        Creates the command to launch the inference server, handling different
        virtualization environments (venv or singularity/apptainer).

        Returns
        -------
        str
            Server launch command.
        """
        if self.is_multinode and self.engine == "sglang":
            return self._generate_multinode_sglang_launch_cmd()

        if self.is_multinode and self.engine == "vllm" and self.use_container:
            return self._generate_multinode_vllm_container_launch_cmd()

        launch_cmd = [""]
        if self.use_container:
            if self.engine == "vllm":
                launch_cmd.extend(CONTAINER_API_KEY_EXPORTS)
            launch_cmd.append(self._container_command())

        if self.engine == "vllm":
            server_lines = self._vllm_serve_command_lines()
            if self.params.get("benchmark"):
                server_lines = self._benchmark_command_lines(server_lines)
        else:
            server_lines = [
                *(
                    line.format(
                        model_weights_path=shlex.quote(self.model_weights_path),
                        model_name=shlex.quote(self.params["model_name"]),
                    )
                    for line in SLURM_SCRIPT_TEMPLATE["launch_cmd"]["sglang"]
                ),
                *_engine_arg_lines(self.params["engine_args"]),
            ]
            server_lines[-1] = server_lines[-1].rstrip(" \\")
        return "\n".join([*launch_cmd, *server_lines])

    def _generate_multinode_vllm_container_launch_cmd(self) -> str:
        """Generate a multi-node vLLM launch with the driver on the Ray head.

        Ray 2.55 resolves the driver's local node by discovering a local raylet
        process. Start Ray head and vLLM inside the same head-node container so
        that discovery works while keeping ``--containall`` enabled.
        """
        container_cmd = self._container_command()
        work_dir = str(self.params.get("work_dir", str(Path.home())))
        runtime_dir = f"{work_dir}/.vec-inf-runtime-$SLURM_JOB_ID"
        head_script = f"{runtime_dir}/head_vllm.sh"

        vllm_lines = self._vllm_serve_command_lines()
        if self.params.get("benchmark"):
            vllm_lines = self._benchmark_command_lines(vllm_lines)

        launch_cmd = [
            "\n# Start Ray head and vLLM in the same head-node container",
            f'vec_inf_runtime_dir="{runtime_dir}"',
            'mkdir -p "$vec_inf_runtime_dir"',
            'head_ready_file="$vec_inf_runtime_dir/ray-head-ready"',
            'workers_started_file="$vec_inf_runtime_dir/ray-workers-started"',
            'rm -f "$head_ready_file" "$workers_started_file"',
            f'head_launch_script="{head_script}"',
            "cat > \"$head_launch_script\" <<'VEC_INF_HEAD_SCRIPT'",
            "#!/bin/bash",
            "set -euo pipefail",
            'head_node_ip="$1"',
            'head_node_port="$2"',
            'cpus_per_task="$3"',
            'head_ready_file="$4"',
            'workers_started_file="$5"',
            'server_port_number="$6"',
            'export VLLM_HOST_IP="$head_node_ip"',
            'export HOST_IP="$head_node_ip"',
            'export RAY_NODE_IP_ADDRESS="$head_node_ip"',
            'export RAY_OVERRIDE_NODE_IP_ADDRESS="$head_node_ip"',
            'export RAY_ADDRESS="$head_node_ip:$head_node_port"',
            "if ! command -v ray >/dev/null 2>&1; then",
            '    echo "[ERROR] Ray is missing from this container. Use an image with ray[default] installed for multinode vLLM." >&2',
            "    exit 127",
            "fi",
            'echo "Starting Ray HEAD at $head_node_ip:$head_node_port"',
            (
                'ray start --head --node-ip-address="$head_node_ip" '
                '--port="$head_node_port" --num-cpus "$cpus_per_task" '
                f"--num-gpus {self.params['gpus_per_node']}"
            ),
            'touch "$head_ready_file"',
            'echo "Waiting for Ray workers to be started..."',
            'while [ ! -f "$workers_started_file" ]; do sleep 1; done',
            'echo "Starting vLLM on Ray head"',
            *vllm_lines,
            "VEC_INF_HEAD_SCRIPT",
            'chmod +x "$head_launch_script"',
            'echo "Starting HEAD and vLLM at $head_node"',
            "(",
            *CONTAINER_API_KEY_EXPORTS,
            'exec srun --nodes=1 --ntasks=1 -w "$head_node" \\',
            f"    {container_cmd}",
            (
                '    bash "$head_launch_script" "$head_node_ip" "$head_node_port" '
                '"$SLURM_CPUS_PER_TASK" "$head_ready_file" '
                '"$workers_started_file" "$server_port_number"'
            ),
            ") &",
            "head_vllm_pid=$!",
            "for _ in $(seq 1 120); do",
            '    if [ -f "$head_ready_file" ]; then break; fi',
            '    if ! kill -0 "$head_vllm_pid" 2>/dev/null; then',
            '        wait "$head_vllm_pid" || exit "$?"',
            '        echo "[ERROR] Ray head exited before becoming ready." >&2',
            "        exit 1",
            "    fi",
            "    sleep 1",
            "done",
            'if [ ! -f "$head_ready_file" ]; then',
            '    echo "[ERROR] Ray head did not become ready." >&2',
            "    exit 1",
            "fi",
            "\n# Start Ray worker nodes",
            "worker_num=$((SLURM_JOB_NUM_NODES - 1))",
            "for ((i = 1; i <= worker_num; i++)); do",
            "    node_i=${nodes_array[$i]}",
            '    echo "Starting WORKER $i at $node_i"',
            '    node_ip=$(srun --nodes=1 --ntasks=1 -w "$node_i" hostname --ip-address)',
            '    echo "Node ip $node_ip"',
            '    srun --nodes=1 --ntasks=1 -w "$node_i" \\',
            f"        {container_cmd}",
            '        bash -c "export VLLM_HOST_IP=$node_ip && export HOST_IP=$node_ip && \\',
            "        export RAY_NODE_IP_ADDRESS=$node_ip && export RAY_OVERRIDE_NODE_IP_ADDRESS=$node_ip && \\",
            '        ray start --address "$ray_head" \\',
            '        --node-ip-address="$node_ip" \\',
            f'        --num-cpus "$SLURM_CPUS_PER_TASK" --num-gpus {self.params["gpus_per_node"]} --block" &',
            "    sleep 5",
            "done",
            'touch "$workers_started_file"',
            'wait "$head_vllm_pid"',
        ]

        return "\n".join(launch_cmd)

    def _vllm_serve_command_lines(self) -> list[str]:
        """Return shell lines for the vLLM serve command."""
        lines = [
            f"vllm serve {shlex.quote(self.model_weights_path)} \\",
            (f"    --served-model-name {shlex.quote(self.params['model_name'])} \\"),
            '    --host "$head_node_ip" \\',
            '    --port "$server_port_number" \\',
        ]

        lines.extend(_engine_arg_lines(self.params["engine_args"]))
        lines.append(VLLM_API_KEY_ARG)

        if (
            self.is_multinode
            and self.params["engine_args"].get("--distributed-executor-backend", False)
            is False
        ):
            lines.append("    --distributed-executor-backend ray \\")

        lines[-1] = lines[-1].rstrip(" \\")
        return lines

    def _generate_multinode_sglang_launch_cmd(self) -> str:
        """Generate the launch command for multi-node sglang setup.

        Returns
        -------
        str
            Multi-node sglang launch command.
        """
        launch_cmd = "\n" + "\n".join(
            SLURM_SCRIPT_TEMPLATE["launch_cmd"]["sglang_multinode"]
        ).format(
            num_nodes=self.params["num_nodes"],
            model_weights_path=shlex.quote(self.model_weights_path),
            model_name=shlex.quote(self.params["model_name"]),
        )

        launch_cmd = launch_cmd.replace(
            "    CONTAINER_PLACEHOLDER\n",
            f"    {self._container_command()}\n" if self.use_container else "",
        )

        args = "\n".join(_engine_arg_lines(self.params["engine_args"], "            "))
        return launch_cmd.replace("SGLANG_ARGS_PLACEHOLDER", args.rstrip(" \\"))

    def write_to_log_dir(self) -> Path:
        """Write the generated Slurm script to its pre-created submission directory."""
        if benchmark := self.params.get("benchmark"):
            script_path = Path(benchmark["run_dir"]) / "benchmark.sbatch"
            script_path.write_text(self._generate_script_content())
            return script_path
        script_path = Path(self.params["log_dir"]) / "launch.sbatch"
        script_path.write_text(self._generate_script_content())
        return script_path


class BatchSlurmScriptGenerator:
    """A class to generate Slurm scripts for batch mode.

    This class handles the generation of Slurm scripts for batch mode, which
    launches multiple inference servers with different configurations in parallel.
    """

    def __init__(self, params: dict[str, Any]):
        self.params = params
        self.script_paths: list[Path] = []
        self.use_container = self.params["venv"] == CONTAINER_MODULE_NAME
        for model_name in self.params["models"]:
            self.params["models"][model_name]["additional_binds"] = (
                f",{self.params['models'][model_name]['bind']}"
                if self.params["models"][model_name].get("bind")
                else ""
            )
            model_weights_dir_name = str(
                self.params["models"][model_name].get("model_weights_dir_name")
                or model_name
            )
            self.params["models"][model_name]["model_weights_path"] = str(
                Path(
                    self.params["models"][model_name]["model_weights_parent_dir"],
                    model_weights_dir_name,
                )
            )

    def _write_to_log_dir(self, script_content: list[str], script_name: str) -> Path:
        """Write the generated Slurm script to the log directory.

        Returns
        -------
        Path
            The Path object to the generated Slurm script file.
        """
        script_path = Path(self.params["log_dir"]) / script_name
        script_path.touch(exist_ok=True)
        script_path.write_text("\n".join(script_content))
        return script_path

    def _generate_model_launch_script(self, model_name: str) -> Path:
        """Generate the bash script for launching individual inference servers.

        Parameters
        ----------
        model_name : str
            The name of the model to launch.

        Returns
        -------
        Path
            The bash script path for launching the inference server.
        """
        # Generate the bash script content
        script_content = []
        model_params = self.params["models"][model_name]
        script_content.append(BATCH_MODEL_LAUNCH_SCRIPT_TEMPLATE["shebang"])
        work_dir = str(self.params.get("work_dir", str(Path.home())))
        if self.use_container:
            script_content.append(BATCH_MODEL_LAUNCH_SCRIPT_TEMPLATE["container_setup"])
            # Ensure bind source exists on each compute node before container launch.
            script_content.append(f'mkdir -p "{work_dir}/.vec-inf-cache"')
        script_content.append(
            BATCH_MODEL_LAUNCH_SCRIPT_TEMPLATE["bind_path"].format(
                work_dir=work_dir,
                model_weights_path=model_params["model_weights_path"],
                additional_binds=model_params["additional_binds"],
            )
        )
        script_content.append(
            "\n".join(
                BATCH_MODEL_LAUNCH_SCRIPT_TEMPLATE["server_address_setup"]
            ).format(src_dir=self.params["src_dir"])
        )
        script_content.append(
            "\n".join(BATCH_MODEL_LAUNCH_SCRIPT_TEMPLATE["write_to_json"]).format(
                het_group_id=model_params["het_group_id"],
                log_dir=self.params["log_dir"],
                slurm_job_name=self.params["slurm_job_name"],
                model_name=model_name,
            )
        )
        if self.use_container:
            if model_params["engine"] == "vllm":
                script_content.extend(CONTAINER_API_KEY_EXPORTS)
            script_content.append(
                BATCH_MODEL_LAUNCH_SCRIPT_TEMPLATE["container_command"].format(
                    image_path=shlex.quote(
                        str(
                            model_params.get("image_path")
                            or IMAGE_PATH[model_params["engine"]]
                        )
                    ),
                )
            )
        script_content.extend(self._generate_batch_model_launch_lines(model_name))
        # Write the bash script to the log directory
        launch_script_path = self._write_to_log_dir(
            script_content, f"launch_{model_name}.sh"
        )
        self.script_paths.append(launch_script_path)
        return launch_script_path

    def _generate_batch_model_launch_lines(self, model_name: str) -> list[str]:
        """Generate launch lines for an individual batch model script."""
        model_params = self.params["models"][model_name]
        launch_lines = [
            "\n".join(
                BATCH_MODEL_LAUNCH_SCRIPT_TEMPLATE["launch_cmd"][model_params["engine"]]
            ).format(
                model_weights_path=model_params["model_weights_path"],
                model_name=model_name,
            )
        ]

        launch_lines.extend(_engine_arg_lines(model_params["engine_args"]))

        if model_params["engine"] == "vllm":
            launch_lines.append(VLLM_API_KEY_ARG)

        launch_lines[-1] = launch_lines[-1].rstrip(" \\")
        return launch_lines

    def _generate_batch_slurm_script_shebang(self) -> str:
        """Generate the shebang for batch mode Slurm script.

        Returns
        -------
        str
            The shebang for batch mode Slurm script.
        """
        shebang = [BATCH_SLURM_SCRIPT_TEMPLATE["shebang"]]

        for arg, value in SLURM_JOB_CONFIG_ARGS.items():
            if self.params.get(value):
                shebang.append(f"#SBATCH --{arg}={self.params[value]}")
        shebang.append("#SBATCH --ntasks=1")
        shebang.append("\n")

        for model_name in self.params["models"]:
            shebang.append(f"# ===== Resource group for {model_name} =====")
            for arg, value in SLURM_JOB_CONFIG_ARGS.items():
                model_params = self.params["models"][model_name]
                if model_params.get(value) and value not in ["out_file", "err_file"]:
                    shebang.append(f"#SBATCH --{arg}={model_params[value]}")
                if value == "model_name":
                    shebang[-1] += "-vec-inf"
            shebang[-1] += "\n"
            shebang.append(BATCH_SLURM_SCRIPT_TEMPLATE["hetjob"])
        # Remove the last hetjob line
        shebang.pop()
        return "\n".join(shebang)

    def generate_batch_slurm_script(self) -> Path:
        """Generate the Slurm script for launching multiple inference servers in batch.

        Returns
        -------
        Path
            The Slurm script for launching multiple inference servers in batch.
        """
        script_content = []

        script_content.append(self._generate_batch_slurm_script_shebang())

        for model_name in self.params["models"]:
            model_params = self.params["models"][model_name]
            script_content.append(f"# ===== Launching {model_name} =====")
            launch_script_path = str(self._generate_model_launch_script(model_name))
            script_content.append(
                BATCH_SLURM_SCRIPT_TEMPLATE["permission_update"].format(
                    script_name=launch_script_path
                )
            )
            script_content.append(
                "\n".join(BATCH_SLURM_SCRIPT_TEMPLATE["launch_model_scripts"]).format(
                    het_group_id=model_params["het_group_id"],
                    out_file=model_params["out_file"],
                    err_file=model_params["err_file"],
                    script_name=launch_script_path,
                )
            )
        script_content.append("wait")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        script_name = f"{self.params['slurm_job_name']}_{timestamp}.sbatch"
        return self._write_to_log_dir(script_content, script_name)
