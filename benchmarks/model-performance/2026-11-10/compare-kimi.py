"""Compare the completed matched EAGLE screen and preserve workload caveats."""
import json
from pathlib import Path

root = Path(__file__).parent
control = json.loads((root/'kimi-control/results/summary.json').read_text())
eagle = json.loads((root/'kimi-eagle3/results/summary.json').read_text())
assert control['state']==eagle['state']=='completed'
assert control['suite_sha256']==eagle['suite_sha256']
pa=json.loads((root/'kimi-control/results/provenance.json').read_text())
pb=json.loads((root/'kimi-eagle3/results/provenance.json').read_text())
for key in ('versions','checkpoint_metadata_sha256','checkpoint_revisions','datasets_sha256'):
    assert pa[key]==pb[key], key
ca=json.loads((root/'kimi-control/serving-config.json').read_text())
cb=json.loads((root/'kimi-eagle3/serving-config.json').read_text())
assert ca['engine_args']=={k:v for k,v in cb['engine_args'].items() if k!='--speculative-config'}
assert ca['env']==cb['env'] and ca['bind']==cb['bind']
old={row['case']:row for row in control['results']}
rows=[]
for new in eagle['results']:
    base=old[new['case']]
    row={'case':new['case'],'metrics':{},'per_repeat_workload_checks':[]}
    for key in ('output_throughput','median_ttft_ms','median_tpot_ms','median_e2el_ms'):
        a,b=base[key],new[key]
        row['metrics'][key]={'control':a,'eagle3':b,'percent_change':100*(b['median']/a['median']-1)}
    for key in ('spec_decode_acceptance_rate','spec_decode_acceptance_length'):
        row[key]=new.get(key)
    for repeat in (1,2):
        name=f"{row['case']}-r{repeat}.json"
        a=json.loads((root/'kimi-control/results'/name).read_text())
        b=json.loads((root/'kimi-eagle3/results'/name).read_text())
        assert a['input_lens']==b['input_lens']
        row['per_repeat_workload_checks'].append(dict(repeat=repeat,input_lens_match=True,output_lens_match=a['output_lens']==b['output_lens'],control_output_tokens=a['total_output_tokens'],eagle_output_tokens=b['total_output_tokens'],identical_responses=sum(x==y for x,y in zip(a['generated_texts'],b['generated_texts'])),responses=len(a['generated_texts'])))
    rows.append(row)
report={'control_job_id':'48872792','eagle_job_id':'48873277','suite_sha256':control['suite_sha256'],'matched_checkpoint_software_dataset_and_inference_args_except_speculation':True,'cases':rows,'limitations':['Two screening repeats, no p99/SLO claim.','Natural-EOS task response lengths and texts differ; fixed-token results are the strict token-matched comparison.','Not a proof of output equivalence, general quality, tool reliability, or full-context concurrency.','EAGLE full 120K request not rerun; startup estimates 164080 KV tokens (1.37x configured context).','TTFT regressed slightly in fixed cases; report decode and first-token tradeoffs separately.'],'decision':'EAGLE3 is the measured decode/throughput winner at C1 and C16 in this screen; no claim it is the optimum speculation/batching configuration.'}
(root/'kimi-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
for row in rows:
    print(row['case'], {key:round(value['percent_change'],2) for key,value in row['metrics'].items()})
