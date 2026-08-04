# Inference request examples

Launch and attach a model with `vec-inf-mn5` first, then point these examples at
the local OpenAI-compatible endpoint (normally `http://127.0.0.1:5678/v1`).

- [`inference`](inference): Examples for sending inference requests
  - [`llm/chat_completions.py`](inference/llm/chat_completions.py): Python example of sending chat completion requests to OpenAI compatible server
  - [`llm/completions.py`](inference/llm/completions.py): Python example of sending completion requests to OpenAI compatible server
  - [`llm/completions.sh`](inference/llm/completions.sh): Bash example of sending completion requests to OpenAI compatible server, supports JSON mode
  - [`text_embedding/embeddings.py`](inference/text_embedding/embeddings.py): Python example of sending text embedding requests to OpenAI compatible server
  - [`vlm/vision_completions.py`](inference/vlm/vision_completions.py): Python example of sending chat completion requests with image attached to prompt to OpenAI compatible server for vision language models
  - [`vlm/video_completions.py`](inference/vlm/video_completions.py): Python example of sending a video URL to Qwen3-VL for timestamped video understanding
- [`logits`](logits): Example for logits generation
  - [`logits.py`](logits/logits.py): Python example of getting logits from hosted model.
