"""Example of how to use the OpenAI API to generate chat completions."""

import os

from openai import OpenAI


# The local URL is shown by `vec-inf-mn5 attach`.
client = OpenAI(
    base_url=os.getenv("VEC_INF_BASE_URL", "http://127.0.0.1:5678/v1"),
    api_key=os.getenv("VEC_INF_API_KEY", "EMPTY"),
)
model_name = os.getenv("VEC_INF_MODEL") or client.models.list().data[0].id

completion = client.chat.completions.create(
    model=model_name,
    messages=[
        {
            "role": "system",
            "content": "You are a pirate chatbot who always responds in pirate speak!",
        },
        {"role": "user", "content": "Who are you?"},
    ],
)

print(completion.model_dump_json())
