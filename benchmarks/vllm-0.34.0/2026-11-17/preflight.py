"""Resolve the four opt-in trials locally; never stage or submit allocations."""
import json
from pathlib import Path
import subprocess
from vec_inf.benchmark.spec import load_overrides, load_suite
from vec_inf.benchmark.submit import prepare

root = Path(__file__).resolve().parent
repo = root.parents[2]
trials = repo / 'vec_inf/config/marenostrum5/trials/vllm-0.34.0'
for name, model, suite_path, experimental in [
    ('deepseek-1017-marlin', 'DeepSeek-V4.1-Flash-1017', 'benchmarks/deepseek-v4.1-flash-1017/2026-11-02/suite.yaml', False),
    ('deepseek-1017-extensible-kv', 'DeepSeek-V4.1-Flash-1017', 'benchmarks/deepseek-v4.1-flash-1017/2026-11-02/suite.yaml', False),
    ('llama-3b', 'Llama-3.2-3B-Instruct', 'benchmarks/model-performance/2026-11-10/llama.suite.yaml', False),
    ('glm-5.3', 'GLM-5.3', 'benchmarks/glm-5.3/2026-11-12/suite.yaml', True),
]:
    suite = load_suite(repo / suite_path)
    overrides = load_overrides(trials / (name + '.yaml'))
    config, request, script = prepare({
        'model_name': model, 'experimental': experimental,
        'run_id': 'preflight-' + name.replace('.', '-'), 'account': 'bsc70',
        'work_dir': '/gpfs/scratch/bsc70/users/bsc070916/vec-inf-work',
        'suite': suite.model_dump(), 'overrides': overrides,
    })
    (root / (name + '.local-resolved.json')).write_text(json.dumps(config, indent=2) + '\n')
    script = script.replace('#!/bin/bash\n', '#!/bin/bash\n# LOCAL RESOLUTION PREVIEW ONLY. Regenerate with bench run on MN5.\n# Local user/source paths below are expected; do not submit this preview.\n', 1)
    (root / (name + '.local-preview.sbatch')).write_text(script)
    subprocess.run(['bash', '-n'], input=script, text=True, check=True)
    print(name, request['suite_sha256'])
