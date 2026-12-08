#!/bin/bash
#SBATCH --job-name=gpt-oss-120b-0109-vec-inf
#SBATCH --partition=acc
#SBATCH --account=bsc70
#SBATCH --chdir=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work
#SBATCH --qos=acc_debug
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=40
#SBATCH --output=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110T135419Z-f0e759c9f42f/server-%j.out
#SBATCH --error=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110T135419Z-f0e759c9f42f/server-%j.err
#SBATCH --ntasks=1
set -eo pipefail
benchmark_cleanup() {
    result=$?
    trap - EXIT
    for pid in $(jobs -pr); do kill -TERM "$pid" 2>/dev/null || true; done
    exit "$result"
}
trap benchmark_cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
if [ -n "${VEC_INF_API_KEY:-}" ]; then
    export SINGULARITYENV_VEC_INF_API_KEY="$VEC_INF_API_KEY"
    export APPTAINERENV_VEC_INF_API_KEY="$VEC_INF_API_KEY"
fi


module load singularity
unset LD_PRELOAD
unset SINGULARITYENV_LD_PRELOAD
unset APPTAINERENV_LD_PRELOAD
unset SINGULARITYENV_LD_LIBRARY_PATH
unset APPTAINERENV_LD_LIBRARY_PATH
mkdir -p "/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/.vec-inf-cache"
export SINGULARITY_BINDPATH=$SINGULARITY_BINDPATH,/dev,/tmp,/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work,/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/.vec-inf-cache:$HOME/.cache,/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/.vec-inf-cache:/cache,/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/gpt-oss-120b-0109,/home/bsc/bsc070916,/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/bench-deps/vllm033-pandas233-20261103:/opt/vec-inf-bench:ro
source /gpfs/home/bsc/bsc070916/repos/vector-inference-mn5/vec_inf/find_port.sh

# Find available port
head_node_ip=$(hostname --ip-address)

server_port_number=$(find_available_port $head_node_ip 8080 65535)
server_address="http://${head_node_ip}:${server_port_number}/v1"
json_path=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110T135419Z-f0e759c9f42f/serving-config.json
python3 - "$json_path" "$server_address" <<'VEC_INF_JSON'
import json
import os
import sys
path, server_address = sys.argv[1:]
with open(path, encoding="utf-8") as source:
    payload = json.load(source)
payload["server_address"] = server_address
payload["slurm_job_id"] = os.environ["SLURM_JOB_ID"]
temporary = path + ".tmp"
with open(temporary, "w", encoding="utf-8") as destination:
    json.dump(payload, destination, indent=4)
    destination.write("\n")
os.replace(temporary, path)
VEC_INF_JSON


singularity exec --nv --cleanenv --env TIKTOKEN_RS_CACHE_DIR=/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/gpt-oss-120b-0109/.tiktoken_cache,XDG_CACHE_HOME=/cache,TMPDIR=/tmp,TMP=/tmp,TEMP=/tmp,TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor,TRITON_CACHE_DIR=/cache/triton,VLLM_ENGINE_READY_TIMEOUT_S=3000,PYTHONPATH=/opt/vec-inf-bench,VLLM_HOST_IP=${VLLM_HOST_IP:-},HOST_IP=${HOST_IP:-},RAY_ADDRESS=${RAY_ADDRESS:-},RAY_NODE_IP_ADDRESS=${RAY_NODE_IP_ADDRESS:-},RAY_OVERRIDE_NODE_IP_ADDRESS=${RAY_OVERRIDE_NODE_IP_ADDRESS:-},NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-},NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-},NCCL_DEBUG=INFO --containall /gpfs/scratch/bsc70/singularity/vllm_openai_0.33.0-cu130-ray.sif \
python3 /gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110T135419Z-f0e759c9f42f/runtime.py --request /gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110T135419Z-f0e759c9f42f/request.json --config /gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110T135419Z-f0e759c9f42f/serving-config.json --output /gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261110T135419Z-f0e759c9f42f/results \
    --base-url "http://${head_node_ip}:${server_port_number}" \
    -- \
vllm serve /gpfs/scratch/bsc70/hpai/storage/projects/heka/models/gpt-oss-120b-0109 \
    --served-model-name gpt-oss-120b-0109 \
    --host "$head_node_ip" \
    --port $server_port_number \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.8 \
    --max-model-len 65536 \
    --kv-cache-dtype fp8_e4m3 \
    --enable-prefix-caching \
    --max-num-seqs 16 \
    --max-num-batched-tokens 4096 \
    --stream-interval 8 \
    --reasoning-parser openai_gptoss \
    --enable-auto-tool-choice \
    --tool-call-parser openai \
    ${VEC_INF_API_KEY:+--api-key} ${VEC_INF_API_KEY:+"$VEC_INF_API_KEY"}