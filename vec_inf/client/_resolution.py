"""Side-effect-free serving configuration resolution shared by all frontends."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from vec_inf.client import _utils as utils
from vec_inf.client._client_vars import (
    ENGINE_SHORT_TO_LONG_MAP,
    SRC_DIR,
    SUPPORTED_ENGINES,
)
from vec_inf.client._exceptions import MissingRequiredFieldsError
from vec_inf.client._slurm_vars import (
    CONTAINER_MODULE_NAME,
    CPU_PER_GPU,
    DISABLE_MEM_DIRECTIVE,
    IMAGE_PATH,
    MAX_CPUS_PER_TASK,
)
from vec_inf.client.config import ModelConfig


class LaunchConfigResolver:
    """Resolve validated model defaults and launch overrides without writing files."""

    def __init__(self, model_config: ModelConfig, kwargs: dict[str, Any] | None = None):
        self.model_config = model_config
        self.model_name = model_config.model_name
        self.kwargs = dict(kwargs or {})
        self.engine = ""

    def _process_engine_args(
        self, arg_string: str, engine_choice: str
    ) -> dict[str, Any]:
        """Process the engine_args string into a dictionary.

        Parameters
        ----------
        arg_string : str
            Comma-separated string of inference engine arguments

        Returns
        -------
        dict[str, Any]
            Processed inference engine arguments as key-value pairs
        """
        engine_args: dict[str, str | bool] = {}
        engine_arg_map = ENGINE_SHORT_TO_LONG_MAP[engine_choice]

        for arg in arg_string.split(","):
            if "=" in arg:
                key, value = arg.split("=")
                if key.strip() in engine_arg_map:
                    key = engine_arg_map[key.strip()]
                engine_args[key.strip()] = value.strip()
            elif "-O" in arg.strip():
                if engine_choice != "vllm":
                    raise ValueError("-O is only supported for vLLM")
                key = engine_arg_map["-O"]
                engine_args[key] = arg.strip()[2:].strip()
            else:
                engine_args[arg.strip()] = True
        return engine_args

    def _process_env_vars(self, env_arg: str) -> dict[str, str]:
        """Process the env string into a dictionary of environment variables.

        Parameters
        ----------
        env_arg : str
            String containing comma separated list of environment variable definitions
            (eg. MY_VAR=1), file paths containing environment variable definitions
            (separated by newlines), or a combination of both
            (eg. 'MY_VAR=5,my_env.env')

        Returns
        -------
        dict[str, str]
            Processed environment variables as key-value pairs.
        """
        env_vars: dict[str, str] = {}
        for arg in env_arg.split(","):
            if "=" in arg:  # Arg is an env var definition
                key, value = arg.split("=")
                env_vars[key.strip()] = value.strip()
            else:  # Arg is a path to a file
                with open(arg, "r") as file:
                    lines = [line.rstrip() for line in file]
                for line in lines:
                    if "=" in line:
                        key, value = line.split("=")
                        env_vars[key.strip()] = value.strip()
                    else:
                        print(f"WARNING: Could not parse env var: {line}")
        return env_vars

    def _engine_check_override(self, params: dict[str, Any]) -> None:
        """Check for engine override in CLI args and warn user.

        Parameters
        ----------
        params : dict[str, Any]
            Dictionary of launch parameters to check
        """

        def overwrite_engine_args(params: dict[str, Any]) -> None:
            engine_args = self._process_engine_args(
                self.kwargs[f"{self.engine}_args"], self.engine
            )
            for key, value in engine_args.items():
                params["engine_args"][key] = value
            del self.kwargs[f"{self.engine}_args"]

        # Infer engine name from engine-specific args if provided
        extracted_engine = ""
        for engine in SUPPORTED_ENGINES:
            if self.kwargs.get(f"{engine}_args"):
                if not extracted_engine:
                    extracted_engine = engine
                else:
                    raise ValueError(
                        "Cannot provide engine-specific args for multiple engines, please choose one"
                    )
        # Check for mismatch between provided engine arg and engine-specific args
        input_engine = self.kwargs.get("engine", "")

        if input_engine and extracted_engine:
            if input_engine != extracted_engine:
                raise ValueError(
                    f"Mismatch between provided engine '{input_engine}' and engine-specific args '{extracted_engine}'"
                )
            self.engine = input_engine
            params["engine_args"] = params[f"{self.engine}_args"]
            overwrite_engine_args(params)
        elif input_engine:
            # Only engine arg in CLI, use default engine args from config
            self.engine = input_engine
            params["engine_args"] = params[f"{self.engine}_args"]
        elif extracted_engine:
            # Only engine-specific args in CLI, infer engine and warn user
            self.engine = extracted_engine
            params["engine_inferred"] = True
            params["engine_args"] = params[f"{self.engine}_args"]
            overwrite_engine_args(params)
        else:
            # No engine-related args in CLI, use defaults from config
            self.engine = params.get("engine", "vllm")
            params["engine_args"] = params[f"{self.engine}_args"]

        # Remove $ENGINE_NAME_args from params as they won't get populated to sjob json.
        for engine in SUPPORTED_ENGINES:
            del params[f"{engine}_args"]

    def _apply_cli_overrides(self, params: dict[str, Any]) -> None:
        """Apply CLI argument overrides to params.

        Parameters
        ----------
        params : dict[str, Any]
            Dictionary of launch parameters to override
        """
        self._engine_check_override(params)

        if self.kwargs.get("env"):
            env_vars = self._process_env_vars(self.kwargs["env"])
            for key, value in env_vars.items():
                params["env"][key] = str(value)
            del self.kwargs["env"]

        if self.kwargs.get("bind") and params.get("bind"):
            params["bind"] = f"{params['bind']},{self.kwargs['bind']}"
            del self.kwargs["bind"]

        for key, value in self.kwargs.items():
            params[key] = value

    def _validate_resource_allocation(self, params: dict[str, Any]) -> None:
        """Validate resource allocation and parallelization settings.

        Parameters
        ----------
        params : dict[str, Any]
            Dictionary of launch parameters to validate

        Raises
        ------
        MissingRequiredFieldsError
            If tensor parallel size is not specified when using multiple GPUs
        ValueError
            If mismatch between total # of GPUs requested and parallelization settings
        """
        if (
            int(params["gpus_per_node"]) > 1
            and params["engine_args"].get("--tensor-parallel-size") is None
        ):
            raise MissingRequiredFieldsError(
                "--tensor-parallel-size is required when gpus_per_node > 1"
            )

        total_gpus_requested = int(params["gpus_per_node"]) * int(params["num_nodes"])

        total_parallel_sizes = (
            int(params["engine_args"].get("--tensor-parallel-size", "1"))
            * int(params["engine_args"].get("--pipeline-parallel-size", "1"))
            * int(params["engine_args"].get("--data-parallel-size", "1"))
        )
        if total_gpus_requested != total_parallel_sizes:
            raise ValueError(
                "Mismatch between total number of GPUs requested and parallelization settings"
            )

    def _setup_log_files(self, params: dict[str, Any]) -> None:
        """Set up log directory and file paths.

        Parameters
        ----------
        params : dict[str, Any]
            Dictionary of launch parameters to set up log files
        """
        params["log_dir"] = Path(params["log_dir"], params["model_family"]).expanduser()
        params["src_dir"] = SRC_DIR

        params["out_file"] = (
            f"{params['log_dir']}/{self.model_name}.%j/{self.model_name}.%j.out"
        )
        params["err_file"] = (
            f"{params['log_dir']}/{self.model_name}.%j/{self.model_name}.%j.err"
        )
        params["json_file"] = (
            f"{params['log_dir']}/{self.model_name}.$SLURM_JOB_ID/{self.model_name}.$SLURM_JOB_ID.json"
        )

    def _apply_cluster_policies(self, params: dict[str, Any]) -> None:
        """Apply optional cluster-specific launch policies."""
        if CPU_PER_GPU is not None:
            gpus_per_node = int(params.get("gpus_per_node", 1))
            params["cpus_per_task"] = min(
                MAX_CPUS_PER_TASK, CPU_PER_GPU * gpus_per_node
            )

        if DISABLE_MEM_DIRECTIVE:
            params.pop("mem_per_node", None)

    def _get_launch_params(self) -> dict[str, Any]:
        """Prepare launch parameters, set log dir, and validate required fields.

        Returns
        -------
        dict[str, Any]
            Dictionary of prepared launch parameters
        """
        params = self.model_config.model_dump(exclude_none=True)

        # Override config defaults with CLI arguments
        original_overrides = self.kwargs
        self.kwargs = dict(original_overrides)
        try:
            self._apply_cli_overrides(params)
        finally:
            self.kwargs = original_overrides

        # Expand vars/user home in work_dir (SBATCH directives don't expand $USER)
        if params.get("work_dir"):
            params["work_dir"] = os.path.expanduser(
                os.path.expandvars(str(params["work_dir"]))
            )

        # Apply cluster-specific resource policy overrides, when configured.
        self._apply_cluster_policies(params)

        # Check for required fields without default vals, will raise an error if missing
        utils.check_required_fields(params)

        # Validate resource allocation and parallelization settings
        self._validate_resource_allocation(params)

        # Convert gpus_per_node and resource_type to gres
        resource_type = params.get("resource_type")
        if resource_type:
            params["gres"] = f"gpu:{resource_type}:{params['gpus_per_node']}"
        else:
            params["gres"] = f"gpu:{params['gpus_per_node']}"

        params["image_path"] = params.get("image_path") or IMAGE_PATH[self.engine]
        if params["venv"] == CONTAINER_MODULE_NAME and not params["image_path"]:
            raise ValueError(
                f"An explicit image_path is required for {self.engine} containers"
            )
        params["model_weights_path"] = str(
            Path(params["model_weights_parent_dir"])
            / (params.get("model_weights_dir_name") or self.model_name)
        )

        # Setup log file paths without creating directories
        self._setup_log_files(params)

        # Convert path to string for JSON serialization
        for field in params:
            # Keep structured fields (dicts/bools) intact
            if field in ["engine_args", "env", "engine_inferred"]:
                continue
            params[field] = str(params[field])

        return params


def resolve_launch_config(
    model_config: ModelConfig, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return the same effective parameters used by serving and benchmarks."""
    return LaunchConfigResolver(model_config, overrides)._get_launch_params()
