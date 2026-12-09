# CPU tool-call parser comparison

`dsml_stream_ab_test.py` drives the installed vLLM Python parser inside each
image using the Flash-1017 tokenizer. The recorded outputs are
[`result_034.json`](result_034.json) and [`result_035.json`](result_035.json).

The local `abstract_parser_*` and `deepseek_v4*_*` Python files are reference
snapshots from the corresponding vLLM releases. The probe imports the installed
parser. The snapshots retain their upstream copyright and are distributed under
the [Apache License 2.0](LICENSE).
