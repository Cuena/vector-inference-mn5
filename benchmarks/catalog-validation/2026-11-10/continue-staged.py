"""Submit a previously staged trial once, retaining scheduler failures."""
import json
import subprocess
import sys
from pathlib import Path
root = Path(sys.argv[1])
if (root/'submission.json').exists():
    print((root/'submission.json').read_text())
    raise SystemExit(0)
config = json.loads((root/'serving-config.json').read_text())
request = json.loads((root/'request.json').read_text())
p = subprocess.run(['sbatch','--parsable',str(root/'benchmark.sbatch')],capture_output=True,text=True)
if p.returncode:
    (root/'submission-failure.json').write_text(json.dumps(dict(stdout=p.stdout,stderr=p.stderr,returncode=p.returncode),indent=2)+'\n')
    print(p.stderr,file=sys.stderr)
    raise SystemExit(p.returncode)
job = p.stdout.strip().split(';')[0]
if not job.isdigit():
    raise RuntimeError(p.stdout)
result = dict(submitted=True,model_name=config['model_name'],run_id=request['run_id'],job_id=job,
              suite_sha256=request['suite_sha256'],config=config,results_dir=config['benchmark']['results_dir'],
              sbatch_script=(root/'benchmark.sbatch').read_text())
(root/'submission.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
