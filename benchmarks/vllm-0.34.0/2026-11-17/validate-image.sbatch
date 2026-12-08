#!/bin/bash
#SBATCH --job-name=vllm-034-gpu-smoke
#SBATCH --account=bsc70
#SBATCH --partition=acc
#SBATCH --qos=acc_debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --time=00:08:00
#SBATCH --output=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/vllm-034-smoke-%j.out
#SBATCH --error=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/vllm-034-smoke-%j.err
set -euo pipefail
module load singularity
task_dir="/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/vllm-034-smoke-${SLURM_JOB_ID}"
mkdir -p "$task_dir"
export SINGULARITYENV_VLLM_ENABLE_CUDA_COMPATIBILITY=0
export SINGULARITYENV_XDG_CACHE_HOME="$task_dir/cache"
export SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR="$task_dir/inductor"
export SINGULARITYENV_TRITON_CACHE_DIR="$task_dir/triton"
export SINGULARITYENV_VLLM_USE_RUST_FRONTEND=1
export SINGULARITYENV_VLLM_ALLREDUCE_USE_SYMM_MEM=0
export SINGULARITYENV_VLLM_ALLREDUCE_USE_FLASHINFER=0
cat > "$task_dir/smoke.py" <<'PY'
def main():
    import ctypes
    import importlib.metadata
    import json
    import os
    from pathlib import Path
    import subprocess
    import torch

    subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv'], check=True)
    for library in ('libcuda.so.1', 'libnvidia-ptxjitcompiler.so.1'):
        ctypes.CDLL(library)
    maps = Path('/proc/self/maps').read_text().splitlines()
    origins = sorted({line.split()[-1] for line in maps if any(name in line for name in ('libcuda.so', 'libnvidia-ptxjitcompiler.so'))})
    assert origins and all('/.singularity.d/libs/' in path for path in origins), origins
    assert os.getenv('VLLM_ENABLE_CUDA_COMPATIBILITY') == '0'
    assert not os.getenv('LD_PRELOAD')
    assert not os.getenv('VLLM_CUDA_COMPATIBILITY_PATH')
    assert importlib.metadata.version('vllm').split('+')[0] == '0.34.0'
    assert torch.version.cuda == '13.0'
    import pandas, datasets
    assert torch.cuda.is_available()
    assert torch.cuda.device_count() == 1
    x = torch.ones((256, 256), device='cuda')
    assert (x @ x)[0, 0].item() == 256
    print('GPU_PROVENANCE', json.dumps({'vllm': importlib.metadata.version('vllm'), 'torch': torch.__version__, 'cuda': torch.version.cuda, 'driver_libraries': origins}), flush=True)
    from vllm import LLM, SamplingParams
    llm = LLM(model='/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/Llama-3.2-1B-Instruct', max_model_len=1024, gpu_memory_utilization=0.3, enforce_eager=True, enable_extensible_kv_cache=False, block_size=16)
    responses = llm.chat([{'role': 'user', 'content': 'What is 1 + 1? Answer with only the number.'}], SamplingParams(temperature=0, max_tokens=16))
    answer = responses[0].outputs[0].text.strip()
    print('SMOKE_ANSWER', repr(answer), flush=True)
    assert answer == '2', answer
    print('GPU_SMOKE_PASSED', flush=True)

if __name__ == '__main__':
    main()
PY
srun singularity exec --nv --cleanenv \
  /gpfs/scratch/bsc70/singularity/vllm_openai_0.34.0-cu130-ray.sif \
  python3 "$task_dir/smoke.py"
