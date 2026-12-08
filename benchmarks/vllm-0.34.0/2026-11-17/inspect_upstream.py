"""Read official registry/GitHub metadata; run on an internet-capable builder."""
import datetime
import hashlib
import json
import urllib.request


def get(url, headers=None):
    request = urllib.request.Request(url, headers=headers or {'User-Agent': 'mn5-vllm-review'})
    with urllib.request.urlopen(request, timeout=90) as response:
        data = response.read()
        return json.loads(data), dict(response.headers), 'sha256:' + hashlib.sha256(data).hexdigest()


token = get('https://auth.docker.io/token?service=registry.docker.io&scope=repository:vllm/vllm-openai:pull')[0]['token']
headers = {'Authorization': 'Bearer ' + token, 'Accept': ', '.join([
    'application/vnd.oci.image.index.v1+json',
    'application/vnd.docker.distribution.manifest.list.v2+json',
    'application/vnd.oci.image.manifest.v1+json',
    'application/vnd.docker.distribution.manifest.v2+json'])}
base = 'https://registry-1.docker.io/v2/vllm/vllm-openai/'
index, response_headers, index_digest = get(base + 'manifests/v0.34.0', headers)
platform = next(m for m in index['manifests'] if m['platform']['architecture'] == 'amd64' and m['platform']['os'] == 'linux')
manifest, _, manifest_digest = get(base + 'manifests/' + platform['digest'], headers)
assert manifest_digest == platform['digest']
config, _, config_digest = get(base + 'blobs/' + manifest['config']['digest'], headers)
assert config_digest == manifest['config']['digest']
release = get('https://api.github.com/repos/vllm-project/vllm/releases/tags/v0.34.0')[0]
result = {
    'checked_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'source_tag': 'vllm/vllm-openai:v0.34.0',
    'source_index_digest': response_headers.get('Docker-Content-Digest', index_digest),
    'source_amd64_manifest': platform['digest'], 'source_config_digest': config_digest,
    'image_config': config['config'],
    'total_compressed_bytes': sum(layer['size'] for layer in manifest['layers']),
    'release': {k: release[k] for k in ('html_url', 'published_at', 'tag_name', 'body')},
    'pull_requests': [],
}
for number in [64893, 63617, 59131, 63155, 63540, 63996, 62359, 64760, 56492, 61258, 63231, 63373]:
    pr = get(f'https://api.github.com/repos/vllm-project/vllm/pulls/{number}')[0]
    record = {k: pr[k] for k in ('number', 'title', 'state', 'draft', 'merged', 'merged_at', 'merge_commit_sha', 'html_url', 'body')}
    if pr['merged']:
        record['release_inclusion'] = {}
        for tag in ('v0.33.0', 'v0.34.0'):
            comparison = get(f'https://api.github.com/repos/vllm-project/vllm/compare/{pr["merge_commit_sha"]}...{tag}')[0]
            record['release_inclusion'][tag] = {
                'status': comparison['status'],
                'included': comparison['status'] in ('ahead', 'identical'),
            }
    result['pull_requests'].append(record)
print(json.dumps(result, indent=2))
