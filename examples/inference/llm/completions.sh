#!/usr/bin/env bash
set -euo pipefail

# Use the local URL printed by `vec-inf-mn5 attach`.
export VEC_INF_BASE_URL="${VEC_INF_BASE_URL:-http://127.0.0.1:5678/v1}"
export VEC_INF_API_KEY="${VEC_INF_API_KEY:-EMPTY}"
if [[ -z "${VEC_INF_MODEL:-}" ]]; then
    VEC_INF_MODEL="$(curl --fail --silent --show-error \
        -H "Authorization: Bearer $VEC_INF_API_KEY" \
        "${VEC_INF_BASE_URL%/}/models" \
        | python3 -c 'import json, sys; print(json.load(sys.stdin)["data"][0]["id"])')"
fi
export VEC_INF_MODEL

python3 - <<'PY' | curl --fail --silent --show-error \
    "${VEC_INF_BASE_URL%/}/completions" \
    -H "Authorization: Bearer $VEC_INF_API_KEY" \
    -H "Content-Type: application/json" \
    --data-binary @-
import json
import os

print(json.dumps({
    "model": os.environ["VEC_INF_MODEL"],
    "prompt": "What is the capital of Canada?",
    "max_tokens": 20,
}))
PY
