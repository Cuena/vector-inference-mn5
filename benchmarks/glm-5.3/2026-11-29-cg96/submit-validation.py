"""Stage the official benchmark runner plus validation checks before submission."""
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from vec_inf.benchmark.submit import prepare

payload = json.load(sys.stdin)
config, request, script = prepare(payload)
root = Path(config['benchmark']['run_dir'])
result = dict(
    submitted=False,
    model_name=payload['model_name'],
    run_id=request['run_id'],
    suite_sha256=request['suite_sha256'],
    config=config,
    sbatch_script=script,
    results_dir=config['benchmark']['results_dir'],
)
if not payload.get('dry_run'):
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    for name, value in [('request.json', request), ('serving-config.json', config)]:
        (root / name).write_text(json.dumps(value, indent=2) + '\n')
    source = Path(__import__('vec_inf.benchmark.runtime', fromlist=['__file__']).__file__)
    shutil.copyfile(source, root / 'runner_core.py')
    shutil.copyfile(Path(__file__).with_name('runtime.py'), root / 'runtime.py')
    (root / 'validation-sources.json').write_text(
        json.dumps(
            {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (root / 'runtime.py', root / 'runner_core.py')
            },
            indent=2,
        )
        + '\n'
    )
    (root / 'benchmark.sbatch').write_text(script)
    process = subprocess.run(
        ['sbatch', '--parsable', str(root / 'benchmark.sbatch')],
        capture_output=True,
        text=True,
    )
    if process.returncode:
        failure = dict(
            returncode=process.returncode,
            stdout=process.stdout,
            stderr=process.stderr,
        )
        (root / 'submission-failure.json').write_text(json.dumps(failure, indent=2) + '\n')
        raise RuntimeError(process.stderr.strip() or process.stdout.strip())
    job = process.stdout.strip().split(';')[0]
    if not re.fullmatch(r'[0-9]+', job):
        raise RuntimeError(process.stdout)
    result.update(submitted=True, job_id=job)
    (root / 'submission.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
