"""CPU-only finished-SIF validation. Never launches model inference on builder."""
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import sys

if '--serve-help' in sys.argv or '--bench-help' in sys.argv:
    import vllm.platforms
    from vllm.platforms.cpu import CpuPlatform
    vllm.platforms.current_platform = CpuPlatform()
    from vllm.entrypoints.cli.main import main
    sys.argv = ['vllm', 'serve', '--help=all'] if '--serve-help' in sys.argv else ['vllm', 'bench', 'serve', '--help=all']
    main()
    raise SystemExit

import ray
import torch
import vllm

packages = ('vllm', 'ray', 'torch', 'triton', 'flashinfer-python', 'humming-kernels',
            'transformers', 'deep-gemm', 'pandas', 'datasets', 'huggingface-hub',
            'tokenizers', 'nvidia-nccl-cu13', 'opentelemetry-sdk')
versions = {}
for package in packages:
    try:
        versions[package] = metadata.version(package)
    except metadata.PackageNotFoundError:
        versions[package] = None
assert vllm.__version__.split('+')[0] == '0.34.0'
assert ray.__version__ == '2.55.1'
assert torch.version.cuda == '13.0'
assert os.environ.get('VLLM_ENABLE_CUDA_COMPATIBILITY') == '0'
assert not os.environ.get('VLLM_CUDA_COMPATIBILITY_PATH')
assert not os.environ.get('LD_PRELOAD')
before = json.loads(Path('/opt/vec-inf/base-packages.json').read_text())
changed = {name: (version, metadata.version(name)) for name, version in before.items() if metadata.version(name) != version}
assert not changed, changed
all_before = json.loads(Path('/opt/vec-inf/base-distributions.json').read_text())
all_after = {(d.metadata['Name'], d.version, str(d.locate_file(''))) for d in metadata.distributions()}
assert all(tuple(d) in all_after for d in all_before)
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
# Use the official benchmark's own loader, with a minimal tokenizer and local JSONL.
import tempfile
from vllm.benchmarks.datasets import CustomDataset
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'custom.jsonl'
    path.write_text(json.dumps({'prompt': 'ping', 'output': 'pong'}) + '\n')
    dataset = CustomDataset(dataset_path=str(path))
    assert len(dataset.data) == 1
    from types import SimpleNamespace
    class Tokenizer:
        def __call__(self, text):
            return SimpleNamespace(input_ids=[1, 2])
    samples = dataset.sample(Tokenizer(), num_requests=1, output_len=16, skip_chat_template=True, no_oversample=True)
    assert samples[0].prompt == 'ping' and samples[0].expected_output_len == 16
print(json.dumps({'versions': versions, 'python': platform.python_version(),
                  'torch_cuda': torch.version.cuda, 'cuda_available_on_builder': torch.cuda.is_available(),
                  'base_packages_changed': changed, 'custom_jsonl_loader': 'passed', 'otlp_exporter_import': 'passed',
                  'cuda_compatibility': os.environ.get('VLLM_ENABLE_CUDA_COMPATIBILITY'),
                  'compatibility_path': os.environ.get('VLLM_CUDA_COMPATIBILITY_PATH'),
                  'ld_preload': os.environ.get('LD_PRELOAD')}, indent=2), flush=True)
if '--ray-worker' in sys.argv:
    ray.init(num_cpus=2, num_gpus=0, include_dashboard=False,
             object_store_memory=128 * 1024 * 1024, _node_ip_address='127.0.0.1',
             _temp_dir='/tmp/vec-inf-vllm034-ray-validation', log_to_driver=False)
    try:
        @ray.remote
        def worker():
            import ray, torch, vllm
            return {'ray': ray.__version__, 'torch': torch.__version__,
                    'vllm': vllm.__version__, 'value': 42}
        result = ray.get(worker.remote(), timeout=60)
        assert result['value'] == 42
        assert result['vllm'].split('+')[0] == '0.34.0'
        print('RAY_WORKER_OK ' + json.dumps(result), flush=True)
    finally:
        ray.shutdown()
