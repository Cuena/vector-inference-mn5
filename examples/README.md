# Request and benchmark examples

Complete [onboarding](../docs/onboarding.md) and launch a model before sending
requests. Install the Python request client locally:

```bash
uv sync --frozen --group dev
export VEC_INF_BASE_URL=http://127.0.0.1:5678/v1
uv run python examples/inference/llm/chat_completions.py
```

Use the URL printed by `launch`, `attach` or `tunnels`; another session may use
port `5679` or higher. All request examples read `VEC_INF_BASE_URL` (default
`http://127.0.0.1:5678/v1`) and `VEC_INF_API_KEY` (default `EMPTY`). If the server
was launched with authentication, use its submission-time key. They discover the
first served model from `/v1/models` unless you set `VEC_INF_MODEL` explicitly.

| Example | Required server capability |
| --- | --- |
| [Chat](inference/llm/chat_completions.py) | Chat completions; works with the verified Llama profile |
| [Python completions](inference/llm/completions.py) | Text completions |
| [Shell completions](inference/llm/completions.sh) | Text completions; local `curl` and `python3` |
| [Embeddings](inference/text_embedding/embeddings.py) | Embedding model; none in the verified catalog |
| [Image request](inference/vlm/vision_completions.py) | Image-capable chat model; verified Kimi/DeepSeek profiles are text only |
| [Video request](inference/vlm/video_completions.py) | Video-capable chat model; set `VIDEO_URL` to media reachable by the server |
| [Log probabilities](inference/llm/logprobs.py) | Text completions with logprobs enabled |

Image/video requests require the compute node to reach the media URL. These
capability examples do not imply a verified profile supports every modality.
The logprob example returns token log probabilities, not raw model logits.

[Benchmark suites](benchmarks) run through `vec-inf-mn5 bench`, with the benchmark
client and server inside the same Slurm allocation. See the
[benchmarking guide](../docs/benchmarking.md) for model-specific reasoning
settings, dependencies, trial overrides and result retrieval.
