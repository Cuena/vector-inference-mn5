"""Example of how to use the OpenAI API to generate embeddings."""

import os

from openai import OpenAI


# The local URL is shown by `vec-inf-mn5 attach`.
client = OpenAI(
    base_url=os.getenv("VEC_INF_BASE_URL", "http://127.0.0.1:5678/v1"),
    api_key=os.getenv("VEC_INF_API_KEY", "EMPTY"),
)
model_name = os.getenv("VEC_INF_MODEL") or client.models.list().data[0].id


input_texts = [
    "The chef prepared a delicious meal.",
]

# test single embedding
embedding_response = client.embeddings.create(
    model=model_name,
    input=input_texts,
    encoding_format="float",
)

print(embedding_response)
