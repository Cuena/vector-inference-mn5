"""Check prepared serving and benchmark flags against finished-image help."""
import json
from pathlib import Path
import re

import yaml

root = Path(__file__).resolve().parent
serve = (root / 'validation-serve-help-all.log').read_text()
bench = (root / 'validation-bench-help-all.log').read_text()
serve_flags = set(re.findall(r'--[a-z][a-z0-9-]*', serve))
bench_flags = set(re.findall(r'--[a-z][a-z0-9-]*', bench))
report = {'serving': {}, 'benchmark': {}}
for path in sorted(root.glob('*.local-resolved.json')):
    config = json.loads(path.read_text())
    flags = set(config['engine_args'])
    missing = sorted(flags - serve_flags)
    report['serving'][path.name] = {'flags_checked': len(flags), 'missing': missing}
    assert not missing, (path.name, missing)
repo = root.parents[2]
suite = yaml.safe_load((repo / 'benchmarks/deepseek-v4.1-flash-1017/2026-11-02/suite.yaml').read_text())
flags = set(suite['args'])
for case in [suite['warmup'], *suite['cases']]:
    flags.update(case['args'])
flags.update(('--backend', '--endpoint', '--model', '--tokenizer', '--served-model-name',
              '--base-url', '--seed', '--num-warmups', '--ready-check-timeout-sec',
              '--save-result', '--save-detailed', '--result-dir', '--result-filename',
              '--percentile-metrics', '--metric-percentiles', '--tokenizer-mode',
              '--trust-remote-code'))
missing = sorted(flags - bench_flags)
report['benchmark'] = {'flags_checked': len(flags), 'missing': missing}
assert not missing, missing
(root / 'cli-verification.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
