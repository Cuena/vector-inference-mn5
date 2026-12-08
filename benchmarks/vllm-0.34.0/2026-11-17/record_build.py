"""Record checked provenance after fetching builder validation evidence."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
repo = root.parents[2]
u = json.loads((root / 'upstream.json').read_text())
log = (root / 'validation-runtime.log').read_text()
start = log.index('{\n  "versions"')
runtime, _ = json.JSONDecoder().raw_decode(log[start:])
assert 'RAY_WORKER_OK ' in log
worker = json.loads(log.split('RAY_WORKER_OK ', 1)[1].splitlines()[0])
assert 'CPU_IMAGE_VALIDATION_PASSED' in (root / 'validation-controller.log').read_text()
recipe = repo / 'containers/vllm_openai_0.34.0-cu130-ray.def'
sha = (root / 'image.sha256').read_text().split()[0]
cli = json.loads((root / 'cli-verification.json').read_text())
report = {
    **runtime,
    'torch_runtime_version': worker['torch'],
    'validated_at_utc': datetime.now(timezone.utc).isoformat(),
    'builder_host': 'openstack', 'builder_directory': '/home/ubuntu/kike_dir',
    'image': 'vllm_openai_0.34.0-cu130-ray.sif',
    'image_bytes': int((root / 'image-bytes.txt').read_text()),
    'image_sha256': sha, 'recipe_sha256': hashlib.sha256(recipe.read_bytes()).hexdigest(),
    'recipe': str(recipe.relative_to(repo)), 'recipe_family': 'vllm_openai',
    'version_token': '0.34.0-cu130-ray',
    **{k: u[k] for k in ('source_tag', 'source_amd64_manifest', 'source_index_digest', 'source_config_digest')},
    'source_commit': '62d4bc3c7e33b1b6c906e233e6af2d3506c482ca',
    'source_cuda_userspace': '13.0.2', 'source_verified_at_utc': u['checked_at_utc'],
    'singularity_test': 'passed (privileged, clean environment)',
    'base_distribution_preservation': 'passed; active versions and every original name/version/location retained, including OS duplicates',
    'ray_worker_test': 'passed (CPU worker imported Ray, Torch and vLLM, returned 42)',
    'cli_help_check': cli,
    'dependency_check': {
        'exit_code': int((root / 'dependency-exit-code.txt').read_text()),
        'output': (root / 'validation-dependencies.log').read_text().strip(),
        'classification': 'Inherited official-base metadata inconsistencies; no base distributions replaced. Runtime checks do not certify tracing deployment.',
    },
    'build_attempts': [
        {'attempt': 1, 'outcome': 'failed: vllm[bench] core resolver hits inherited OpenTelemetry mismatch', 'evidence': str((root / 'build-attempt-1.log').relative_to(repo))},
        {'attempt': 2, 'outcome': 'failed: incorrect effective-version comparison against inactive OS metadata duplicates', 'evidence': str((root / 'build-attempt-2.log').relative_to(repo))},
        {'attempt': 3, 'outcome': 'passed: additive extras, full base preservation and embedded tests', 'evidence': str((root / 'build-controller.log').relative_to(repo))},
    ],
    'build_log': '/home/ubuntu/kike_dir/singularity-build-vllm_openai_0.34.0-cu130-ray.log',
    'validation_evidence': str(root.relative_to(repo)),
    'gpu_validation': 'Not performed: user explicitly requested preparation only, no GPU jobs.',
    'deployment_status': 'Not promoted; verified catalog and environment default retained at their validated images.',
    'mn5_image_path': '/gpfs/scratch/bsc70/singularity/vllm_openai_0.34.0-cu130-ray.sif',
}
(repo / 'containers/vllm_openai_0.34.0-cu130-ray.build.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'image_sha256': sha, 'versions': runtime['versions'], 'dependency_check_exit': report['dependency_check']['exit_code']}, indent=2))
