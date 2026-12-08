"""Experiment-only answer/tool/context checks, using the unchanged official runner."""
import json
import os
import time
import urllib.request
import runner_core as core


class ValidationRunner(core.BenchmarkRun):
    def post(self, route, body):
        self.check()
        headers = {'Content-Type': 'application/json'}
        key = os.getenv('VEC_INF_API_KEY') or os.getenv('OPENAI_API_KEY')
        if key:
            headers['Authorization'] = 'Bearer ' + key
        req = urllib.request.Request(
            self.args.base_url + route,
            data=json.dumps(body).encode(),
            headers=headers,
        )
        with urllib.request.urlopen(
            req, timeout=max(1, min(300, self.deadline - time.monotonic()))
        ) as response:
            return json.load(response)

    def validation(self):
        checks = []
        extra = self.suite['args'].get('--extra-body', {})
        base = dict(
            model=self.config['model_name'],
            temperature=0,
            max_tokens=1024,
            **extra,
        )

        def save(name, action):
            row = {'name': name, 'passed': False}
            checks.append(row)
            try:
                action(row)
            except Exception as exc:
                row['error'] = f'{type(exc).__name__}: {exc}'
            core.write_json(
                self.output / 'validation.json',
                {'checks': checks, 'passed': all(c['passed'] for c in checks)},
            )

        def answer(row, prompt, expected):
            result = self.post(
                '/v1/chat/completions',
                dict(base, messages=[{'role': 'user', 'content': prompt}]),
            )
            row['response'] = result
            content = (result['choices'][0]['message'].get('content') or '').strip()
            row['passed'] = content == expected

        save(
            'arithmetic',
            lambda row: answer(
                row, 'Calculate 17 * 23. Reply with only the integer.', '391'
            ),
        )
        save(
            'instruction',
            lambda row: answer(
                row,
                'Reply with exactly this word and nothing else: marenostrum',
                'marenostrum',
            ),
        )

        def tool(row):
            messages = [
                {
                    'role': 'user',
                    'content': (
                        'Use get_weather to look up the weather in Barcelona. '
                        'Do not guess the weather.'
                    ),
                }
            ]
            tools = [
                {
                    'type': 'function',
                    'function': {
                        'name': 'get_weather',
                        'description': 'Look up current weather for a city.',
                        'parameters': {
                            'type': 'object',
                            'properties': {'city': {'type': 'string'}},
                            'required': ['city'],
                        },
                    },
                }
            ]
            result = self.post(
                '/v1/chat/completions',
                dict(base, messages=messages, tools=tools, tool_choice='auto'),
            )
            row['response'] = result
            msg = result['choices'][0]['message']
            calls = msg.get('tool_calls') or []
            valid = (
                len(calls) == 1
                and calls[0]['function']['name'] == 'get_weather'
                and json.loads(calls[0]['function']['arguments'])
                .get('city', '')
                .lower()
                == 'barcelona'
            )
            if valid:
                messages += [
                    msg,
                    {
                        'role': 'tool',
                        'tool_call_id': calls[0]['id'],
                        'content': '{"city":"Barcelona","temperature_c":19,"condition":"sunny"}',
                    },
                ]
                follow = self.post(
                    '/v1/chat/completions',
                    dict(base, messages=messages, tools=tools, tool_choice='auto'),
                )
                row['followup'] = follow
                text = follow['choices'][0]['message'].get('content') or ''
                valid = (
                    '19' in text
                    and not follow['choices'][0]['message'].get('tool_calls')
                )
            row['passed'] = valid

        if self.config['engine_args'].get('--enable-auto-tool-choice'):
            save('automatic-tool-roundtrip', tool)

        def context(row):
            limit = int(self.config['engine_args']['--max-model-len'])
            target = limit - 256

            def messages(n):
                return [
                    {
                        'role': 'user',
                        'content': (' padding' * n)
                        + '\nReply with exactly: capacity-ok',
                    }
                ]

            lo, hi = 1, limit * 2
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                count = self.post(
                    '/tokenize',
                    {
                        'model': base['model'],
                        'messages': messages(mid),
                        'add_generation_prompt': True,
                        **extra,
                    },
                ).get('count')
                if count <= target:
                    lo = mid
                else:
                    hi = mid
            result = self.post(
                '/v1/chat/completions',
                dict(base, messages=messages(lo), max_tokens=128),
            )
            row.update(
                response=result, configured_context=limit, filler_repetitions=lo
            )
            usage = result.get('usage', {})
            row['passed'] = (
                limit - 1024 <= usage.get('prompt_tokens', 0) <= limit - 128
                and result['choices'][0]['finish_reason'] in ('stop', 'length')
            )
            row['answer_matches'] = (
                result['choices'][0]['message'].get('content') or ''
            ).strip() == 'capacity-ok'

        save('near-limit-context-capacity', context)
        print(
            'Validation results: '
            + json.dumps(
                [
                    {k: v for k, v in c.items() if k not in ('response', 'followup')}
                    for c in checks
                ]
            ),
            flush=True,
        )

    def run_case(self, case, repeat, measured, seed):
        super().run_case(case, repeat, measured, seed)
        if not measured:
            self.validation()


core.BenchmarkRun = ValidationRunner
if __name__ == '__main__':
    core.main()
