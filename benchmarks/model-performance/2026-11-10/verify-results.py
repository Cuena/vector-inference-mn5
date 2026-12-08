"""Cross-check official performance JSON without treating absent quality tests as failures."""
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
    assert row['valid'], (name,'invalid runner result')
    result = json.loads(path.read_text())
    args = {**summary['suite']['args'], **next(c['args'] for c in [*summary['suite']['cases'],summary['suite']['warmup']] if c['name']==row['case'])}
    assert result['completed']==args['--num-prompts'] and result['failed']==0
    for key in ('completed','total_input_tokens','total_output_tokens','output_throughput','median_ttft_ms','median_tpot_ms'):
        assert math.isclose(result[key],row['metrics'][key],rel_tol=1e-10), (name,key)
    assert sum(result['input_lens'])==result['total_input_tokens']
    assert sum(result['output_lens'])==result['total_output_tokens']
    if args['--dataset-name']=='random':
        assert all(n==args['--random-output-len'] for n in result['output_lens'])
    checks.append(dict(name=name,completed=result['completed'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),passed=True))
report=dict(performance_completed=summary['state']=='completed',official_files=checks,measured_requests=sum(c['metrics']['completed'] for c in summary['cases'] if c['measured']),suite_sha256=summary['suite_sha256'],metrics=summary['results'])
(root/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('official_files','metrics')},indent=2))
