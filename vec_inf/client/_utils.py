"""Utility functions shared between CLI and API.

This module provides utility functions for managing SLURM jobs, server status checks,
and configuration handling for the vector inference package.
"""

import json
import os
import re
import subprocess
import warnings
from pathlib import Path
from typing import Any, Optional, Union, cast

import requests  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]

from vec_inf.client._client_vars import MODEL_READY_SIGNATURE, SERVING_CONFIG_FILENAME
from vec_inf.client._exceptions import MissingRequiredFieldsError
from vec_inf.client._slurm_vars import REQUIRED_ARGS
from vec_inf.client.config import ModelConfig
from vec_inf.client.models import ModelStatus


def run_bash_command(command: str) -> tuple[str, str]:
    """Run a bash command and return the output.

    Parameters
    ----------
    command : str
        The bash command to execute

    Returns
    -------
    tuple[str, str]
        A tuple containing (stdout, stderr) from the command execution
    """
    process = subprocess.Popen(
        command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    return process.communicate()


def extract_sbatch_job_id(output: str) -> str | None:
    """Extract the SLURM job id from `sbatch` output.

    Parameters
    ----------
    output : str
        The stdout output from an `sbatch` invocation.

    Returns
    -------
    str | None
        The job id as a string if found, otherwise None.
    """
    match = re.search(r"\bSubmitted batch job\s+(\d+)\b", output)
    if not match:
        return None
    return match.group(1)


def _slurm_log_path(job_name: str, job_id: str, log_type: str, log_dir: str) -> Path:
    job_id = str(job_id)
    if "+" in job_id:
        main_job_id, het_job_id = job_id.split("+")
        job_id = str(int(main_job_id) + int(het_job_id))
    return Path(log_dir, f"{job_name}.{job_id}.{log_type}")


def serving_config_path(job_name: str, job_id: str, log_dir: str) -> Path:
    """Locate metadata for staged and legacy serving jobs."""
    staged = Path(log_dir, SERVING_CONFIG_FILENAME)
    if staged.is_file():
        return staged
    return _slurm_log_path(job_name, job_id, "json", log_dir)


def read_slurm_log(
    slurm_job_name: str,
    slurm_job_id: str,
    slurm_log_type: str,
    log_dir: str,
) -> Union[list[str], str, dict[str, str]]:
    """Read the slurm log file.

    Parameters
    ----------
    slurm_job_name : str
        Name of the SLURM job
    slurm_job_id : str
        ID of the SLURM job
    slurm_log_type : str
        Type of log file to read ('out', 'err', or 'json')
    log_dir : str
        Directory containing log files

    Returns
    -------
    Union[list[str], str, dict[str, str]]
        Contents of the log file:
        - list[str] for 'out' and 'err' logs
        - dict[str, str] for 'json' logs
        - str for error messages if file not found
    """
    if slurm_log_type == "json":
        file_path = serving_config_path(slurm_job_name, slurm_job_id, log_dir)
    else:
        file_path = _slurm_log_path(
            slurm_job_name, slurm_job_id, slurm_log_type, log_dir
        )
    try:
        if slurm_log_type == "json":
            with file_path.open("r") as file:
                json_content: dict[str, str] = json.load(file)
                return json_content
        else:
            with file_path.open("r", errors="replace") as file:
                return file.readlines()
    except FileNotFoundError:
        return f"LOG FILE NOT FOUND: {file_path}"


def is_server_running(
    slurm_job_name: str, slurm_job_id: str, log_dir: str
) -> Union[str, ModelStatus, tuple[ModelStatus, str]]:
    """Scan stderr for startup progress and fatal diagnostics.

    Parameters
    ----------
    slurm_job_name : str
        Name of the SLURM job
    slurm_job_id : str
        ID of the SLURM job
    log_dir : str
        Directory containing log files

    Returns
    -------
    Union[str, ModelStatus, tuple[ModelStatus, str]]
        - str: Error message if logs cannot be read
        - ModelStatus: Current status of the server
        - tuple[ModelStatus, str]: Status and error message if server failed
    """
    log_content = read_slurm_log(slurm_job_name, slurm_job_id, "err", log_dir)
    if isinstance(log_content, str):
        return log_content

    # Patterns that indicate fatal errors (not just warnings)
    fatal_error_patterns = [
        "traceback",
        "exception:",
        "error:",
    ]

    # Patterns to ignore (non-fatal warnings/info messages)
    ignore_patterns = [
        "deprecated",
        "futurewarning",
        "userwarning",
        "deprecationwarning",
        # Ray emits this warning on compute nodes without outbound Internet.
        # It immediately falls back to hostname resolution and continues startup.
        "failed to determine local ip via external connectivity",
        "slurmstepd: error:",  # SLURM cancellation messages (often after server started)
    ]

    ready_signature_found = False
    fatal_error_line = None

    for line in log_content:
        line_lower = line.lower()

        # Check for ready signature first - if found, server is running
        if MODEL_READY_SIGNATURE in line:
            ready_signature_found = True
            # Startup completed despite earlier diagnostics.
            fatal_error_line = None
            continue

        # Skip lines that match known non-fatal patterns.
        if re.search(r"\bwarn(?:ing)?\b", line_lower) or any(
            ignore_pattern in line_lower for ignore_pattern in ignore_patterns
        ):
            continue

        if re.search(r"\b(?:ERROR|FATAL|CRITICAL)(?=[:\s\]])", line) or any(
            pattern in line_lower for pattern in fatal_error_patterns
        ):
            fatal_error_line = line.rstrip("\n")

    # If we found a fatal error, mark as failed
    if fatal_error_line:
        return (ModelStatus.FAILED, fatal_error_line)

    # If ready signature was found and no fatal errors, server is running
    if ready_signature_found:
        return "RUNNING"

    # Otherwise, still launching
    return ModelStatus.LAUNCHING


def get_base_url(slurm_job_name: str, slurm_job_id: str, log_dir: str) -> str:
    """Get the base URL of a model.

    Parameters
    ----------
    slurm_job_name : str
        Name of the SLURM job
    slurm_job_id : str
        ID of the SLURM job
    log_dir : str
        Directory containing log files

    Returns
    -------
    str
        Base URL of the model server or error message if not found
    """
    log_content = read_slurm_log(slurm_job_name, slurm_job_id, "json", log_dir)
    if isinstance(log_content, str):
        return log_content

    server_addr = cast(dict[str, str], log_content).get("server_address")
    return server_addr if server_addr else "URL NOT FOUND"


def model_health_check(
    slurm_job_name: str, slurm_job_id: str, log_dir: str
) -> tuple[ModelStatus, Union[str, int]]:
    """Check the health of a running model on the cluster.

    Parameters
    ----------
    slurm_job_name : str
        Name of the SLURM job
    slurm_job_id : str
        ID of the SLURM job
    log_dir : str
        Directory containing log files

    Returns
    -------
    tuple[ModelStatus, Union[str, int]]
        Tuple containing:
        - ModelStatus: Current status of the model
        - Union[str, int]: Either HTTP status code or error message
    """
    base_url = get_base_url(slurm_job_name, slurm_job_id, log_dir)
    if not base_url.startswith("http"):
        return (ModelStatus.FAILED, base_url)
    health_check_url = base_url.removesuffix("/v1").rstrip("/") + "/health"

    try:
        response = requests.get(health_check_url, timeout=5)
        # Check if the request was successful
        if response.status_code == 200:
            return (ModelStatus.READY, response.status_code)
        return (ModelStatus.FAILED, response.status_code)
    except requests.exceptions.RequestException as e:
        return (ModelStatus.FAILED, str(e))


def load_config(
    config_path: Optional[str] = None, *, include_experimental: bool = False
) -> list[ModelConfig]:
    """Load the model configuration.

    Loads configuration from explicit and environment-derived paths.

    Parameters
    ----------
    config_path : Optional[str]
        Path to the configuration file
    include_experimental : bool
        Explicitly include sibling experimental recipes for inspection/testing.

    Returns
    -------
    list[ModelConfig]
        List of validated model configurations

    Notes
    -----
    Configuration is loaded from:
    1. User path: specified by `config_path`
    2. `VEC_INF_CONFIG_DIR/models.yaml` (set by the MN5 orchestration layer)
    3. The packaged MN5 model catalog
    """

    def load_yaml_config(path: Path) -> dict[str, Any]:
        """Load YAML config with error handling."""
        try:
            with path.open() as f:
                return yaml.safe_load(f) or {}
        except FileNotFoundError as err:
            raise FileNotFoundError(f"Could not find config: {path}") from err
        except yaml.YAMLError as err:
            raise ValueError(f"Error parsing YAML config at {path}: {err}") from err

    def process_config(config: dict[str, Any]) -> list[ModelConfig]:
        """Process the config based on the config type."""
        return [
            ModelConfig(model_name=name, **model_data)
            for name, model_data in config.get("models", {}).items()
        ]

    def load_catalog(path: Path) -> list[ModelConfig]:
        result = process_config(load_yaml_config(path))
        experimental = path.with_name("experimental-models.yaml")
        if include_experimental and experimental.exists() and path != experimental:
            result += process_config(load_yaml_config(experimental))
        return result

    # 1. If config_path is given, use only that
    if config_path:
        return load_catalog(Path(config_path))

    # 2. The MN5 orchestration layer points the remote process at its deployed config.
    env_config_dir = os.getenv("VEC_INF_CONFIG_DIR")
    if env_config_dir:
        env_dir_model_path = Path(env_config_dir, "models.yaml")
        if env_dir_model_path.exists():
            return load_catalog(env_dir_model_path)
        warnings.warn(
            f"WARNING: Could not find user config: {str(env_dir_model_path)}. Falling back to default config.",
            UserWarning,
            stacklevel=2,
        )

    # 3. Otherwise, use the packaged MN5 catalog.
    default_path = (
        Path(__file__).resolve().parent.parent
        / "config"
        / "marenostrum5"
        / "models.yaml"
    )
    return load_catalog(default_path)


def parse_launch_output(output: str) -> tuple[str, dict[str, str]]:
    """Parse output from model launch command.

    Parameters
    ----------
    output : str
        Raw output from the launch command

    Returns
    -------
    tuple[str, dict[str, str]]
        Tuple containing:
        - str: SLURM job ID
        - dict[str, str]: Dictionary of parsed configuration parameters

    Notes
    -----
    Extracts the SLURM job ID and configuration parameters from the launch
    command output. Configuration parameters are parsed from key-value pairs
    in the output text.
    """
    slurm_job_id = output.split(" ")[-1].strip().strip("\n")

    # Extract config parameters
    config_dict = {}
    output_lines = output.split("\n")[:-2]
    for line in output_lines:
        if ": " in line:
            key, value = line.split(": ", 1)
            config_dict[key.lower().replace(" ", "_")] = value

    return slurm_job_id, config_dict


def is_power_of_two(n: int) -> bool:
    """Check if a number is a power of two.

    Parameters
    ----------
    n : int
        The number to check
    """
    return n > 0 and (n & (n - 1)) == 0


def find_matching_dirs(
    log_dir: Path,
    model_family: Optional[str] = None,
    model_name: Optional[str] = None,
    job_id: Optional[int] = None,
    before_job_id: Optional[int] = None,
) -> list[Path]:
    """
    Find log directories based on filtering criteria.

    Parameters
    ----------
    log_dir : Path
        The base directory containing model family directories.
    model_family : str, optional
        Filter to only search inside this family.
    model_name : str, optional
        Filter to only match model names.
    job_id : int, optional
        Filter to only match this exact SLURM job ID.
    before_job_id : int, optional
        Filter to only include job IDs less than this value.

    Returns
    -------
    list[Path]
        List of directories that match the criteria and can be deleted.
    """
    matched = []

    if not log_dir.exists() or not log_dir.is_dir():
        raise FileNotFoundError(f"Log directory does not exist: {log_dir}")

    if not model_family and not model_name and not job_id and not before_job_id:
        return [log_dir]

    for family_dir in log_dir.iterdir():
        if not family_dir.is_dir():
            continue
        if model_family and family_dir.name != model_family:
            continue

        if model_family and not model_name and not job_id and not before_job_id:
            return [family_dir]

        for job_dir in family_dir.iterdir():
            if not job_dir.is_dir():
                continue

            try:
                name_part, id_part = job_dir.name.rsplit(".", 1)
                parsed_id = int(id_part)
            except ValueError:
                continue

            if model_name and name_part != model_name:
                continue
            if job_id is not None and parsed_id != job_id:
                continue
            if before_job_id is not None and parsed_id >= before_job_id:
                continue

            matched.append(job_dir)

    return matched


def check_required_fields(params: dict[str, Any]) -> dict[str, Any]:
    """Check for required fields without default vals and their corresponding env vars.

    Parameters
    ----------
    params : dict[str, Any]
        Dictionary of parameters to check.
    """
    env_overrides: dict[str, str] = {}

    if not REQUIRED_ARGS:
        return env_overrides
    for arg in REQUIRED_ARGS:
        if not params.get(arg):
            default_value = os.getenv(str(REQUIRED_ARGS[arg]))
            if default_value:
                params[arg] = default_value
                env_overrides[arg] = default_value
            else:
                raise MissingRequiredFieldsError(
                    f"{arg} is required, please set it in the command arguments or environment variables"
                )
    return env_overrides
