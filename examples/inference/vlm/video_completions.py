"""Send a video-understanding request to a video-capable MN5 endpoint."""

import os

from openai import OpenAI


# The local endpoint is shown by `vec-inf-mn5 attach`.
client = OpenAI(
    base_url=os.getenv("VEC_INF_BASE_URL", "http://127.0.0.1:5678/v1"),
    api_key=os.getenv("VEC_INF_API_KEY", "EMPTY"),
)
model_name = os.getenv("VEC_INF_MODEL") or client.models.list().data[0].id

# The server fetches the video, so its compute node must be able to reach this URL.
video_url = os.getenv(
    "VIDEO_URL",
    "https://commondatastorage.googleapis.com/gtv-videos-bucket/"
    "sample/ForBiggerFun.mp4",
)

completion = client.chat.completions.create(
    model=model_name,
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
