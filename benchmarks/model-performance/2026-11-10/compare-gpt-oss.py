"""Compare completed GPT-OSS TP4/TP2 cases, retaining token and GPU differences."""
import json
from pathlib import Path

root=Path(__file__).parent
summaries=[json.loads((root/name/'results/summary.json').read_text()) for name in ('gpt-oss-control','gpt-oss-tp2')]
assert all(s['state']=='completed' for s in summaries)
assert summaries[0]['suite_sha256']==summaries[1]['suite_sha256']
provenance=[json.loads((root/name/'results/provenance.json').read_text()) for name in ('gpt-oss-control','gpt-oss-tp2')]
for key in ('versions','checkpoint_metadata_sha256','checkpoint_revisions','datasets_sha256'):
    assert provenance[0][key]==provenance[1][key], key
configs=[json.loads((root/name/'serving-config.json').read_text()) for name in ('gpt-oss-control','gpt-oss-tp2')]
assert configs[0]['env']==configs[1]['env'] and configs[0]['bind']==configs[1]['bind']
assert {k:v for k,v in configs[0]['engine_args'].items() if k!='--tensor-parallel-size'}=={k:v for k,v in configs[1]['engine_args'].items() if k!='--tensor-parallel-size'}
rows=[]
for a,b in zip(summaries[0]['results'],summaries[1]['results'],strict=True):
    assert a['case']==b['case']
    row={'case':a['case'],'metrics':{},'per_repeat_workload_checks':[]}
    for key in ('output_throughput','median_ttft_ms','median_tpot_ms','median_e2el_ms'):
        row['metrics'][key]={'tp4':a[key],'tp2':b[key],'percent_change':100*(b[key]['median']/a[key]['median']-1)}
    row['output_tok_s_per_gpu']={'tp4':a['output_throughput']['median']/4,'tp2':b['output_throughput']['median']/2,'percent_change':100*(2*b['output_throughput']['median']/a['output_throughput']['median']-1)}
    for repeat in (1,2):
        name=f"{row['case']}-r{repeat}.json"
        x,y=[json.loads((root/profile/'results'/name).read_text()) for profile in ('gpt-oss-control','gpt-oss-tp2')]
        assert x['input_lens']==y['input_lens']
        row['per_repeat_workload_checks'].append({'repeat':repeat,'input_lens_match':True,'output_lens_match':x['output_lens']==y['output_lens'],'tp4_output_tokens':x['total_output_tokens'],'tp2_output_tokens':y['total_output_tokens'],'identical_responses':sum(i==j for i,j in zip(x['generated_texts'],y['generated_texts'],strict=True)),'responses':len(x['generated_texts'])})
    rows.append(row)
report={'control_job_id':'48873923','candidate_job_id':'48875958','suite_sha256':summaries[0]['suite_sha256'],'gpus':[4,2],'cases':rows,'decision':'Retain TP4 for the user target of C1 speed and C16 aggregate throughput. TP2 is an efficiency alternative, not a speed improvement.','limitations':['Two screening repeats, not an SLO or exhaustive optimum.','Task output lengths/texts differ; fixed-token comparison is strict.','Both use low reasoning effort; thinking/effort alternatives unmeasured.','Changed GPU allocation and associated CPU allocation are intrinsic to this TP comparison.','TP2 startup capacity estimate is not a fresh full-context request or tool-correctness test.']}
(root/'gpt-oss-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
for row in rows:
    print(row['case'],round(row['metrics']['output_throughput']['percent_change'],2),'% throughput;',round(row['output_tok_s_per_gpu']['percent_change'],2),'% per GPU')
