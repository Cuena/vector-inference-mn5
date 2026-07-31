"""Send a video-understanding request to a Qwen3-VL vec-inf endpoint."""

import os

from openai import OpenAI


# Find the endpoint with `vec-inf status $JOB_ID`.
client = OpenAI(
    base_url=os.getenv("VEC_INF_BASE_URL", "http://gpuXXX:XXXX/v1"),
    api_key=os.getenv("VEC_INF_API_KEY", "EMPTY"),
)

# The server fetches the video, so its compute node must be able to reach this URL.
video_url = os.getenv(
    "VIDEO_URL",
    "https://commondatastorage.googleapis.com/gtv-videos-bucket/"
    "sample/ForBiggerFun.mp4",
)

completion = client.chat.completions.create(
    model=os.getenv("VEC_INF_MODEL", "Qwen3-VL-30B-A3B-Instruct"),
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Summarize the video, then list the main events in "
                        "chronological order with approximate timestamps."
                    ),
                },
                {
                    "type": "video_url",
                    "video_url": {"url": video_url},
                },
            ],
        }
    ],
    max_completion_tokens=512,
)

print(completion.choices[0].message.content)
