"""Request token log probabilities from a text-completion server."""

import os

from openai import OpenAI


# The local URL is shown by `vec-inf-mn5 attach`.
client = OpenAI(
    base_url=os.getenv("VEC_INF_BASE_URL", "http://127.0.0.1:5678/v1"),
    api_key=os.getenv("VEC_INF_API_KEY", "EMPTY"),
)
model_name = os.getenv("VEC_INF_MODEL") or client.models.list().data[0].id

completion = client.completions.create(
    model=model_name,
    prompt="Where is the capital of Canada?",
    max_tokens=1,
    logprobs=5,  # Requires a server configured to allow at least 5 logprobs
)

print(completion.choices[0].logprobs)
