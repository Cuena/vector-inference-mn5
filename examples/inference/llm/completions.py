"""Example of how to use the OpenAI API to generate completions."""

from openai import OpenAI


# The local URL is shown by `vec-inf-mn5 attach`.
client = OpenAI(base_url="http://127.0.0.1:5678/v1", api_key="EMPTY")

# Update the model path accordingly
completion = client.completions.create(
    model="Meta-Llama-3.1-8B-Instruct",
    prompt="Where is the capital of Canada?",
    max_tokens=20,
)

print(completion)
