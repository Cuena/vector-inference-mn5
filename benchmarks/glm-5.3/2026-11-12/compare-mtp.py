"""Compare matched GLM MTP5/MTP1 trials using archived official output."""
import json
from pathlib import Path

root = Path(__file__).parent
profiles = ('run', 'mtp1')
summaries = [json.loads((root / p / 'results/summary.json').read_text()) for p in profiles]
assert all(s['state'] == 'completed' for s in summaries)
assert summaries[0]['suite_sha256'] == summaries[1]['suite_sha256']
configs = [json.loads((root / p / 'serving-config.json').read_text()) for p in profiles]
for key in ('env', 'bind', 'image_path', 'gpus_per_node', 'num_nodes', 'model_weights_path'):
    assert configs[0][key] == configs[1][key], key
args = [dict(c['engine_args']) for c in configs]
specs = [json.loads(a.pop('--speculative-config')) for a in args]
assert args[0] == args[1]
assert specs == [{'method': 'mtp', 'num_speculative_tokens': 5}, {'method': 'mtp', 'num_speculative_tokens': 1}]
provenance = [json.loads((root / p / 'results/provenance.json').read_text()) for p in profiles]
for key in ('versions', 'checkpoint_metadata_sha256', 'checkpoint_revisions', 'datasets_sha256', 'runner_sha256'):
    assert provenance[0][key] == provenance[1][key], key
rows = []
for a, b in zip(summaries[0]['results'], summaries[1]['results'], strict=True):
    assert a['case'] == b['case']
    row = {'case': a['case'], 'metrics': {}, 'workload_checks': []}
    for key in ('output_throughput', 'median_ttft_ms', 'median_tpot_ms', 'median_e2el_ms', 'spec_decode_acceptance_rate', 'spec_decode_acceptance_length'):
        row['metrics'][key] = {'mtp5': a[key], 'mtp1': b[key], 'percent_change': 100 * (b[key]['median'] / a[key]['median'] - 1)}
    for repeat in (1, 2):
        name = f"{a['case']}-r{repeat}.json"
        x, y = [json.loads((root / p / 'results' / name).read_text()) for p in profiles]
        assert x['input_lens'] == y['input_lens']
        row['workload_checks'].append({'repeat': repeat, 'input_lens_match': True, 'output_lens_match': x['output_lens'] == y['output_lens'], 'mtp5_output_tokens': x['total_output_tokens'], 'mtp1_output_tokens': y['total_output_tokens'], 'identical_responses': sum(i == j for i, j in zip(x['generated_texts'], y['generated_texts'], strict=True)), 'responses': len(x['generated_texts'])})
    rows.append(row)
report = {'control_job_id': '48960715', 'candidate_job_id': '48963791', 'same_software_checkpoint_workload_settings': True, 'only_inference_change': 'MTP5 -> MTP1', 'cases': rows, 'decision': 'Retain MTP5: MTP1 loses C1 speed and C16 aggregate throughput.', 'limitations': ['Two screening repeats; not exhaustive optimization.', 'Task lengths and texts may differ; fixed outputs are matched at 512 tokens.', 'Small TTFT improvements do not offset slower TPOT/end-to-end latency.', 'No answer/tool/full-context validation.']}
(root / 'mtp-comparison.json').write_text(json.dumps(report, indent=2) + '\n')
for r in rows:
    print(r['case'], round(r['metrics']['output_throughput']['percent_change'], 2), '% throughput')
