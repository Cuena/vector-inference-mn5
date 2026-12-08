"""Compare one kernel/cache trial with the retained GLM MTP5 control."""
import json
import sys
from pathlib import Path

root = Path(__file__).parent
candidate = sys.argv[1]
flag, expected, baseline_expected = {'deep-gemm': ('--moe-backend', 'deep_gemm', None), 'flashinfer': ('--attention-backend', 'FLASHINFER_MLA_SPARSE_SM90', None), 'fp8-kv': ('--kv-cache-dtype', 'fp8_ds_mla', 'auto'), 'fp8-kv-retry2': ('--kv-cache-dtype', 'fp8_ds_mla', 'auto')}[candidate]
profiles = ('run', candidate)
s = [json.loads((root / p / 'results/summary.json').read_text()) for p in profiles]
assert all(x['state'] == 'completed' for x in s)
assert s[0]['suite_sha256'] == s[1]['suite_sha256']
c = [json.loads((root / p / 'serving-config.json').read_text()) for p in profiles]
for key in ('bind', 'image_path', 'gpus_per_node', 'num_nodes', 'model_weights_path'):
    assert c[0][key] == c[1][key], key
envs = [dict(x['env']) for x in c]
for env in envs:
    env.pop('NCCL_DEBUG', None)
    env.pop('NCCL_DEBUG_SUBSYS', None)
assert envs[0] == envs[1], 'Non-diagnostic environment differs'
args = [dict(x['engine_args']) for x in c]
assert args[0].pop(flag, None) == baseline_expected
assert args[1].pop(flag) == expected
assert args[0] == args[1]
p = [json.loads((root / x / 'results/provenance.json').read_text()) for x in profiles]
for key in ('versions', 'checkpoint_metadata_sha256', 'checkpoint_revisions', 'datasets_sha256', 'runner_sha256'):
    assert p[0][key] == p[1][key], key
rows = []
for a, b in zip(s[0]['results'], s[1]['results'], strict=True):
    assert a['case'] == b['case']
    row = {'case': a['case'], 'metrics': {}, 'workload_checks': []}
    for key in ('output_throughput', 'median_ttft_ms', 'median_tpot_ms', 'median_e2el_ms'):
        row['metrics'][key] = {'baseline': a[key], 'candidate': b[key], 'percent_change': 100 * (b[key]['median'] / a[key]['median'] - 1)}
    for repeat in (1, 2):
        name = f"{a['case']}-r{repeat}.json"
        x, y = [json.loads((root / profile / 'results' / name).read_text()) for profile in profiles]
        assert x['input_lens'] == y['input_lens']
        row['workload_checks'].append({'repeat': repeat, 'input_lens_match': True, 'output_lens_match': x['output_lens'] == y['output_lens'], 'baseline_output_tokens': x['total_output_tokens'], 'candidate_output_tokens': y['total_output_tokens'], 'identical_responses': sum(i == j for i, j in zip(x['generated_texts'], y['generated_texts'], strict=True)), 'responses': len(x['generated_texts'])})
    rows.append(row)
report = {'control_job_id': s[0]['job_id'], 'candidate_job_id': s[1]['job_id'], 'only_changed_argument': flag, 'candidate_value': expected, 'matched_software_checkpoint_suite_settings_inputs': True, 'cases': rows, 'limitations': ['Two screening repeats.', 'Task lengths and text may differ; fixed outputs are matched at 512.', 'No answer/tool/full-context validation.']}
(root / f'{candidate}-comparison.json').write_text(json.dumps(report, indent=2) + '\n')
for row in rows:
    print(row['case'], round(row['metrics']['output_throughput']['percent_change'], 2), '% throughput')
