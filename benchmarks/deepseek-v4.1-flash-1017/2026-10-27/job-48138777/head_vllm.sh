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
