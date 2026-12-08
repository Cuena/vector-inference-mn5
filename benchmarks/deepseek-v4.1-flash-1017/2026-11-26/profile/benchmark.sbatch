#!/bin/bash
#SBATCH --job-name=DeepSeek-V4.1-Flash-1017-vec-inf
#SBATCH --partition=acc
#SBATCH --account=bsc70
#SBATCH --chdir=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work
#SBATCH --qos=acc_bsccs
#SBATCH --time=00:35:00
#SBATCH --nodes=2
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=80
#SBATCH --output=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261126T172143Z-fcab7e8d9969/server-%j.out
#SBATCH --error=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261126T172143Z-fcab7e8d9969/server-%j.err
#SBATCH --ntasks-per-node=1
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
export SINGULARITY_BINDPATH=$SINGULARITY_BINDPATH,/dev,/tmp,/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work,/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/.vec-inf-cache:$HOME/.cache,/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/.vec-inf-cache:/cache,/gpfs/scratch/bsc70/hpai/storage/projects/heka/models/DeepSeek-V4.1-Flash-1017,/home/bsc/bsc070916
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
json_path=/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261126T172143Z-fcab7e8d9969/serving-config.json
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
python3 /gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261126T172143Z-fcab7e8d9969/runtime.py --request /gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261126T172143Z-fcab7e8d9969/request.json --config /gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261126T172143Z-fcab7e8d9969/serving-config.json --output /gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/20261126T172143Z-fcab7e8d9969/results \
    --base-url "http://${head_node_ip}:${server_port_number}" \
    -- \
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
    --max-num-batched-tokens 8192 \
    --max-num-seqs 16 \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --tool-call-parser deepseek_v41 \
    --speculative-config '{"method":"dspark","num_speculative_tokens":3,"draft_sample_method":"greedy","enable_adaptive_verification":false}' \
    --moe-backend marlin \
    --disable-prefix-caching \
    --disable-extensible-kv-cache \
    --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work/benchmarks/deepseek1017-034-profile-20261126/traces", "torch_profiler_with_stack": false, "torch_profiler_record_shapes": false, "torch_profiler_with_memory": false, "torch_profiler_use_gzip": true, "ignore_frontend": true, "delay_iterations": 8, "max_iterations": 16}' \
    ${VEC_INF_API_KEY:+--api-key} ${VEC_INF_API_KEY:+"$VEC_INF_API_KEY"}
VEC_INF_HEAD_SCRIPT
chmod +x "$head_launch_script"
echo "Starting HEAD and vLLM at $head_node"
srun --nodes=1 --ntasks=1 -w "$head_node" \
    singularity exec --nv --cleanenv --env VLLM_ENGINE_READY_TIMEOUT_S=3600,VLLM_USE_RUST_FRONTEND=1,VLLM_ALLREDUCE_USE_SYMM_MEM=0,VLLM_ALLREDUCE_USE_FLASHINFER=0,XDG_CACHE_HOME=/cache,TMPDIR=/tmp,TMP=/tmp,TEMP=/tmp,TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor,TRITON_CACHE_DIR=/cache/triton,VLLM_MARLIN_USE_ATOMIC_ADD=1,HUMMING_CACHE_DIR=/tmp/vec-inf-humming-$SLURM_JOB_ID,HUMMING_TMP_DIR=/tmp/vec-inf-humming-$SLURM_JOB_ID-tmp,VLLM_HOST_IP=${VLLM_HOST_IP:-},HOST_IP=${HOST_IP:-},RAY_ADDRESS=${RAY_ADDRESS:-},RAY_NODE_IP_ADDRESS=${RAY_NODE_IP_ADDRESS:-},RAY_OVERRIDE_NODE_IP_ADDRESS=${RAY_OVERRIDE_NODE_IP_ADDRESS:-},NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-},NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-},NCCL_DEBUG=INFO --containall /gpfs/scratch/bsc70/singularity/vllm_openai_0.34.0-cu130-ray.sif \
    bash "$head_launch_script" "$head_node_ip" "$head_node_port" "$SLURM_CPUS_PER_TASK" "$head_ready_file" "$workers_started_file" "$server_port_number" &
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
        singularity exec --nv --cleanenv --env VLLM_ENGINE_READY_TIMEOUT_S=3600,VLLM_USE_RUST_FRONTEND=1,VLLM_ALLREDUCE_USE_SYMM_MEM=0,VLLM_ALLREDUCE_USE_FLASHINFER=0,XDG_CACHE_HOME=/cache,TMPDIR=/tmp,TMP=/tmp,TEMP=/tmp,TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor,TRITON_CACHE_DIR=/cache/triton,VLLM_MARLIN_USE_ATOMIC_ADD=1,HUMMING_CACHE_DIR=/tmp/vec-inf-humming-$SLURM_JOB_ID,HUMMING_TMP_DIR=/tmp/vec-inf-humming-$SLURM_JOB_ID-tmp,VLLM_HOST_IP=${VLLM_HOST_IP:-},HOST_IP=${HOST_IP:-},RAY_ADDRESS=${RAY_ADDRESS:-},RAY_NODE_IP_ADDRESS=${RAY_NODE_IP_ADDRESS:-},RAY_OVERRIDE_NODE_IP_ADDRESS=${RAY_OVERRIDE_NODE_IP_ADDRESS:-},NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-},NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-},NCCL_DEBUG=INFO --containall /gpfs/scratch/bsc70/singularity/vllm_openai_0.34.0-cu130-ray.sif \
        bash -c "export VLLM_HOST_IP=$node_ip && export HOST_IP=$node_ip && \
        export RAY_NODE_IP_ADDRESS=$node_ip && export RAY_OVERRIDE_NODE_IP_ADDRESS=$node_ip && \
        ray start --address "$ray_head" \
        --node-ip-address="$node_ip" \
        --num-cpus "$SLURM_CPUS_PER_TASK" --num-gpus 4 --block" &
    sleep 5
done
touch "$workers_started_file"
wait "$head_vllm_pid"