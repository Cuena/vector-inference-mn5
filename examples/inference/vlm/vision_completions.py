"""Example of using the OpenAI API to generate completions for vision tasks."""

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
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/d/dd/Gfp-wisconsin-madison-the-nature-boardwalk.jpg/2560px-Gfp-wisconsin-madison-the-nature-boardwalk.jpg",
                    },
                },
            ],
        }
    ],
    max_tokens=50,
)

print(completion)
