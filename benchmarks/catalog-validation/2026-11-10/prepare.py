"""Create bounded trial overrides and normalized suites; never edit verified models."""
from pathlib import Path
import yaml
from vec_inf.benchmark.spec import BenchmarkSuite

ROOT = Path(__file__).parent
IMAGE = '/gpfs/scratch/bsc70/singularity/vllm_openai_0.33.0-cu130-ray.sif'
common_args = {'--enable-prefix-caching': True, '--max-num-seqs': 16,
               '--max-num-batched-tokens': 4096, '--stream-interval': 8, '--config': None}
common_env = {'XDG_CACHE_HOME': '/cache', 'TMPDIR': '/tmp', 'TMP': '/tmp',
              'TEMP': '/tmp', 'TORCHINDUCTOR_CACHE_DIR': '/cache/torchinductor',
              'TRITON_CACHE_DIR': '/cache/triton', 'VLLM_ENGINE_READY_TIMEOUT_S': '3000'}
for slug, minutes, extra_args, extra_env, body in [
    ('llama', 30, {'--enable-auto-tool-choice': True, '--tool-call-parser': 'llama3_json'}, {}, {}),
    ('gpt-oss', 45, {'--reasoning-parser': 'openai_gptoss', '--enable-auto-tool-choice': True,
                     '--tool-call-parser': 'openai'}, {}, {'reasoning_effort': 'low'}),
    ('kimi', 60, {'--speculative-config': None, '--safetensors-load-strategy': 'lazy',
                  '--moe-backend': 'marlin'}, {'DRAFT_MODEL': None,
                  'VLLM_ALLREDUCE_USE_SYMM_MEM': '0', 'VLLM_ALLREDUCE_USE_FLASHINFER': '0'},
     {'chat_template_kwargs': {'thinking': False}}),
]:
    overrides = {'image_path': IMAGE, 'cuda_compat_shim': False, 'time': f'00:{minutes:02}:00' if minutes < 60 else '01:00:00',
                 'qos': 'acc_debug', 'partition': 'acc', 'bind': '/home/bsc/$USER',
                 'env': {**common_env, **extra_env}, 'vllm_args': {**common_args, **extra_args}}
    suite = yaml.safe_load(Path('examples/benchmarks/random.yaml').read_text())
    suite.update(name=f'{slug}-033-verify', repeats=3, ready_timeout_seconds=(2400 if slug=='kimi' else 1200),
                 case_timeout_seconds=600, run_timeout_seconds=minutes*60-300)
    suite['args']['--extra-body'] = body
    suite['cases'] = [
        {'name': 'c1', 'args': {'--num-prompts': 16, '--max-concurrency': 1}},
        {'name': 'c4', 'args': {'--num-prompts': 32, '--max-concurrency': 4}},
        {'name': 'c16', 'args': {'--num-prompts': 64, '--max-concurrency': 16}},
        {'name': 'long-generation', 'args': {'--num-prompts': 1, '--max-concurrency': 1, '--random-output-len': 2048}},
    ]
    BenchmarkSuite.model_validate(suite)
    (ROOT/f'{slug}.overrides.yaml').write_text(yaml.safe_dump(overrides, sort_keys=False))
    (ROOT/f'{slug}.suite.yaml').write_text(yaml.safe_dump(suite, sort_keys=False))
