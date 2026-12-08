#!/bin/bash
#SBATCH --job-name=DS41-1017-official-bench
#SBATCH --partition=acc
#SBATCH --account=bsc70
#SBATCH --chdir=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work
#SBATCH --qos=acc_debug
#SBATCH --time=02:00:00
#SBATCH --nodes=2
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --output=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/deepseek-v4.1-flash-1017/2026-10-27/server-%j.out
#SBATCH --error=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/deepseek-v4.1-flash-1017/2026-10-27/server-%j.err
#SBATCH --ntasks-per-node=1


# Replay the saved serving command; benchmark orchestration runs only in this allocation.
set -e
benchmark_root="/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/deepseek-v4.1-flash-1017/2026-10-27"
job_output="$benchmark_root/job-$SLURM_JOB_ID"
mkdir -p "$job_output"
head_vllm_pid=""
worker_pids=()
cleanup() {
    result=$?
    trap - EXIT
    for pid in "${worker_pids[@]}" "$head_vllm_pid"; do
        if [ -n "$pid" ]; then kill -TERM "$pid" 2>/dev/null || true; fi
    done
    echo "Benchmark allocation finishing with exit status $result"
    exit "$result"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
cp "$benchmark_root/source/job-48075240.json" "$job_output/resolved-serving-config.json"
cp "$benchmark_root/benchmark.sbatch" "$job_output/benchmark.sbatch"
cp "$benchmark_root/run_benchmarks.py" "$job_output/run_benchmarks.py"
scontrol show job "$SLURM_JOB_ID" > "$job_output/slurm-job.txt"
srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=1 bash -c 'hostname; nvidia-smi --query-gpu=index,name,memory.total,driver_version,pci.bus_id --format=csv; lscpu' > "$job_output/hardware.txt"

module load singularity
unset LD_PRELOAD
unset SINGULARITYENV_LD_PRELOAD
unset APPTAINERENV_LD_PRELOAD
unset SINGULARITYENV_LD_LIBRARY_PATH
unset APPTAINERENV_LD_LIBRARY_PATH
mkdir -p "/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/.vec-inf-cache"
export SINGULARITY_BINDPATH=$SINGULARITY_BINDPATH,/dev,/tmp,/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work,/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/.vec-inf-cache:$HOME/.cache,/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/.vec-inf-cache:/cache,/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/DeepSeek-V4.1-Flash-1017,/home/bsc/$USER,$HOME/repos/vector-inference-mn5/patches/vllm-0.31.0/pp-raw-input-ids/vllm/v1/worker/gpu/model_runner.py:/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_runner.py:ro,$HOME/repos/vector-inference-mn5/patches/vllm-0.31.0/pp-raw-input-ids/vllm/v1/worker/gpu/cudagraph_utils.py:/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/cudagraph_utils.py:ro,$HOME/repos/vector-inference-mn5/patches/vllm-0.31.0/pp-kv-cache-groups/vllm/v1/core/kv_cache_utils.py:/usr/local/lib/python3.12/dist-packages/vllm/v1/core/kv_cache_utils.py:ro
source /gpfs/home/bsc/bsc070916/repos/vector-inference-mn5/vec_inf/find_port.sh

# Get list of nodes
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)
head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)
export VLLM_HOST_IP=$head_node_ip
export HOST_IP=$head_node_ip
export RAY_NODE_IP_ADDRESS=$head_node_ip
export RAY_OVERRIDE_NODE_IP_ADDRESS=$head_node_ip
export SINGULARITYENV_VLLM_HOST_IP=$head_node_ip
export SINGULARITYENV_HOST_IP=$head_node_ip
export SINGULARITYENV_RAY_NODE_IP_ADDRESS=$head_node_ip
export SINGULARITYENV_RAY_OVERRIDE_NODE_IP_ADDRESS=$head_node_ip
export APPTAINERENV_VLLM_HOST_IP=$head_node_ip
export APPTAINERENV_HOST_IP=$head_node_ip
export APPTAINERENV_RAY_NODE_IP_ADDRESS=$head_node_ip
export APPTAINERENV_RAY_OVERRIDE_NODE_IP_ADDRESS=$head_node_ip

# Check for RDMA devices and set environment variable accordingly
if ! command -v ibv_devices >/dev/null 2>&1; then
   echo "ibv_devices not found; forcing TCP. (No RDMA userland on host?)"
   export NCCL_IB_DISABLE=1
   export NCCL_ENV_ARG="--env NCCL_IB_DISABLE=1"
else
   # Pick GID index based on link layer (IB vs RoCE)
   if ibv_devinfo 2>/dev/null | grep -q "link_layer:.*Ethernet"; then
       # RoCEv2 typically needs a nonzero GID index; 3 is common, try 2 if your fabric uses it
       export NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-3}
       export NCCL_ENV_ARG="--env NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-3}"
   else
       # Native InfiniBand => GID 0
       export NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-0}
       export NCCL_ENV_ARG="--env NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-0}"
   fi
fi

# Ray head address
head_node_port=$(find_available_port $head_node_ip 20000 65535)
ray_head=$head_node_ip:$head_node_port
echo "Ray Head IP: $ray_head"
export RAY_ADDRESS=$ray_head
export SINGULARITYENV_RAY_ADDRESS=$ray_head
export APPTAINERENV_RAY_ADDRESS=$ray_head

server_port_number=$(find_available_port $head_node_ip 8080 65535)
server_address="http://${head_node_ip}:${server_port_number}/v1"

json_path="$job_output/resolved-serving-config.json"
python3 - "$json_path" "$server_address" <<'VEC_INF_JSON'
import json
import os
import sys
path, server_address = sys.argv[1:]
with open(path, encoding="utf-8") as source:
    payload = json.load(source)
payload["source_job_id"] = payload["slurm_job_id"]
payload["slurm_job_id"] = os.environ["SLURM_JOB_ID"]
payload["server_address"] = server_address
payload["out_file"] = os.path.join(os.path.dirname(os.path.dirname(path)), "server-" + payload["slurm_job_id"] + ".out")
payload["err_file"] = payload["out_file"].replace(".out", ".err")
payload["json_file"] = path
temporary = path + ".tmp"
with open(temporary, "w", encoding="utf-8") as destination:
    json.dump(payload, destination, indent=4)
    destination.write("\n")
os.replace(temporary, path)
VEC_INF_JSON

# Start Ray head and vLLM in the same head-node container
vec_inf_runtime_dir="/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/.vec-inf-runtime-$SLURM_JOB_ID"
mkdir -p "$vec_inf_runtime_dir"
head_ready_file="$vec_inf_runtime_dir/ray-head-ready"
workers_started_file="$vec_inf_runtime_dir/ray-workers-started"
rm -f "$head_ready_file" "$workers_started_file"
head_launch_script="/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/.vec-inf-runtime-$SLURM_JOB_ID/head_vllm.sh"
cat > "$head_launch_script" <<'VEC_INF_HEAD_SCRIPT'
#!/bin/bash
set -euo pipefail
head_node_ip="$1"
head_node_port="$2"
cpus_per_task="$3"
head_ready_file="$4"
workers_started_file="$5"
server_port_number="$6"
benchmark_root="$7"
job_output="$8"
benchmark_job_id="$9"
server_pid=""
cleanup_server() {
    result=$?
    trap - EXIT
    if [ -n "$server_pid" ]; then kill -TERM "$server_pid" 2>/dev/null || true; fi
    exit "$result"
}
trap cleanup_server EXIT
export VLLM_HOST_IP="$head_node_ip"
export HOST_IP="$head_node_ip"
export RAY_NODE_IP_ADDRESS="$head_node_ip"
export RAY_OVERRIDE_NODE_IP_ADDRESS="$head_node_ip"
export RAY_ADDRESS="$head_node_ip:$head_node_port"
if ! command -v ray >/dev/null 2>&1; then
    echo "[ERROR] Ray is missing from this container. Use an image with ray[default] installed for multinode vLLM." >&2
    exit 127
fi
echo "Starting Ray HEAD at $head_node_ip:$head_node_port"
ray start --head --node-ip-address="$head_node_ip" --port="$head_node_port" --num-cpus "$cpus_per_task" --num-gpus 4
touch "$head_ready_file"
echo "Waiting for Ray workers to be started..."
while [ ! -f "$workers_started_file" ]; do sleep 1; done
echo "Starting vLLM on Ray head"
vllm serve /gpfs/scratch/bsc70/hpai/storage/projects/heka/models/DeepSeek-V4.1-Flash-1017 \
    --served-model-name DeepSeek-V4.1-Flash-1017 \
    --host "$head_node_ip" \
    --port "$server_port_number" \
    --distributed-executor-backend ray \
    --tensor-parallel-size 8 \
    --pipeline-parallel-size 1 \
    --enable-expert-parallel \
    --enable-ep-weight-filter \
    --safetensors-load-strategy lazy \
    --trust-remote-code \
    --language-model-only \
    --engram-config '{"cpu_offload":true}' \
    --max-model-len 262144 \
    --gpu-memory-utilization 0.9 \
    --enable-chunked-prefill \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 16 \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --tool-call-parser deepseek_v41 \
    --speculative-config '{"method":"dspark","num_speculative_tokens":3,"draft_sample_method":"greedy","enable_adaptive_verification":false}' \
    ${VEC_INF_API_KEY:+--api-key} ${VEC_INF_API_KEY:+"$VEC_INF_API_KEY"} &
server_pid=$!
# Run the official CPU benchmark client in this same allocated container.
# The driver waits for /health before issuing any inference requests.
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 "$job_output/run_benchmarks.py" \
    --base-url "http://$head_node_ip:$server_port_number" \
    --job-id "$benchmark_job_id" --output "$job_output" > "$job_output/driver.log" 2>&1
VEC_INF_HEAD_SCRIPT
chmod +x "$head_launch_script"
cp "$head_launch_script" "$job_output/head_vllm.sh"
echo "Starting HEAD and vLLM at $head_node"
srun --nodes=1 --ntasks=1 -w "$head_node" \
    singularity exec --bind /gpfs/scratch/bsc70/singularity/vllm_openai_0.31.0-cu130-ray.sif:/gpfs/scratch/bsc70/singularity/vllm_openai_0.31.0-cu130-ray.sif:ro --nv --cleanenv --env VLLM_ENGINE_READY_TIMEOUT_S=3600,VLLM_USE_RUST_FRONTEND=1,VLLM_ALLREDUCE_USE_SYMM_MEM=0,VLLM_ALLREDUCE_USE_FLASHINFER=0,XDG_CACHE_HOME=/cache,TMPDIR=/tmp,TMP=/tmp,TEMP=/tmp,TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor,TRITON_CACHE_DIR=/cache/triton,VLLM_MARLIN_USE_ATOMIC_ADD=1,VLLM_HOST_IP=${VLLM_HOST_IP:-},HOST_IP=${HOST_IP:-},RAY_ADDRESS=${RAY_ADDRESS:-},RAY_NODE_IP_ADDRESS=${RAY_NODE_IP_ADDRESS:-},RAY_OVERRIDE_NODE_IP_ADDRESS=${RAY_OVERRIDE_NODE_IP_ADDRESS:-},NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-},NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-},NCCL_DEBUG=INFO --containall /gpfs/scratch/bsc70/singularity/vllm_openai_0.31.0-cu130-ray.sif \
    bash "$head_launch_script" "$head_node_ip" "$head_node_port" "$SLURM_CPUS_PER_TASK" "$head_ready_file" "$workers_started_file" "$server_port_number" "$benchmark_root" "$job_output" "$SLURM_JOB_ID" &
head_vllm_pid=$!
for _ in $(seq 1 120); do
    if [ -f "$head_ready_file" ]; then break; fi
    if ! kill -0 "$head_vllm_pid" 2>/dev/null; then
        wait "$head_vllm_pid" || exit "$?"
        echo "[ERROR] Ray head exited before becoming ready." >&2
        exit 1
    fi
    sleep 1
done
if [ ! -f "$head_ready_file" ]; then
    echo "[ERROR] Ray head did not become ready." >&2
    exit 1
fi

# Start Ray worker nodes
worker_num=$((SLURM_JOB_NUM_NODES - 1))
for ((i = 1; i <= worker_num; i++)); do
    node_i=${nodes_array[$i]}
    echo "Starting WORKER $i at $node_i"
    node_ip=$(srun --nodes=1 --ntasks=1 -w "$node_i" hostname --ip-address)
    echo "Node ip $node_ip"
    srun --nodes=1 --ntasks=1 -w "$node_i" \
        singularity exec --nv --cleanenv --env VLLM_ENGINE_READY_TIMEOUT_S=3600,VLLM_USE_RUST_FRONTEND=1,VLLM_ALLREDUCE_USE_SYMM_MEM=0,VLLM_ALLREDUCE_USE_FLASHINFER=0,XDG_CACHE_HOME=/cache,TMPDIR=/tmp,TMP=/tmp,TEMP=/tmp,TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor,TRITON_CACHE_DIR=/cache/triton,VLLM_MARLIN_USE_ATOMIC_ADD=1,VLLM_HOST_IP=${VLLM_HOST_IP:-},HOST_IP=${HOST_IP:-},RAY_ADDRESS=${RAY_ADDRESS:-},RAY_NODE_IP_ADDRESS=${RAY_NODE_IP_ADDRESS:-},RAY_OVERRIDE_NODE_IP_ADDRESS=${RAY_OVERRIDE_NODE_IP_ADDRESS:-},NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-},NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-},NCCL_DEBUG=INFO --containall /gpfs/scratch/bsc70/singularity/vllm_openai_0.31.0-cu130-ray.sif \
        bash -c "export VLLM_HOST_IP=$node_ip && export HOST_IP=$node_ip && \
        export RAY_NODE_IP_ADDRESS=$node_ip && export RAY_OVERRIDE_NODE_IP_ADDRESS=$node_ip && \
        ray start --address "$ray_head" \
        --node-ip-address="$node_ip" \
        --num-cpus "$SLURM_CPUS_PER_TASK" --num-gpus 4 --block" &
    worker_pids+=("$!")
    sleep 5
done
touch "$workers_started_file"

wait "$head_vllm_pid"
echo "Official benchmark results: $job_output"
