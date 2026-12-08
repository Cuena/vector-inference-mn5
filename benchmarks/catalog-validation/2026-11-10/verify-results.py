"""Check original official result files against the runner summaries."""
import hashlib
import json
import math
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = json.loads((root/'results/summary.json').read_text())
checks = []
for row in summary['cases']:
    name = f"{row['case']}-r{row['repeat']}" if row['measured'] else 'warmup'
    path = root/'results'/f'{name}.json'
    if not row['valid']:
        checks.append(dict(name=name,passed=False,error='Runner marked invalid'))
        continue
    result = json.loads(path.read_text())
    assert result['completed'] == row['metrics']['completed'] and result['failed'] == 0
    for key in ('total_input_tokens','total_output_tokens','output_throughput','median_ttft_ms','median_tpot_ms'):
        assert math.isclose(result[key],row['metrics'][key],rel_tol=1e-10), (name,key)
    assert sum(result['input_lens']) == result['total_input_tokens'], name
    assert sum(result['output_lens']) == result['total_output_tokens'], name
    checks.append(dict(name=name,passed=True,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
validation = json.loads((root/'results/validation.json').read_text()) if (root/'results/validation.json').exists() else None
report = dict(performance_completed=summary['state']=='completed' and all(c['passed'] for c in checks),
              official_files=checks, measured_requests=sum(c.get('metrics',{}).get('completed',0) for c in summary['cases'] if c['measured']),
              validation_passed=validation['passed'] if validation else False,
              validation_checks=[{k:c[k] for k in ('name','passed')} for c in validation['checks']] if validation else [],
              metrics=summary['results'])
(root/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('metrics','official_files')},indent=2))
