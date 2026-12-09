"""Run paired cold and warm cache cases and save server-side counter deltas."""

import re
import time

import runtime


COUNTERS = ('prefix_cache_queries', 'prefix_cache_hits', 'num_preemptions')
COUNTER_LINE = re.compile(r'^vllm:(\w+)_total(?:\{[^}]*\})?\s+(\S+)')


def counters(base_url):
    totals = {}
    for line in runtime.http(base_url, '/metrics').splitlines():
        match = COUNTER_LINE.match(line)
        if match and match[1] in COUNTERS:
            name, value = match.groups()
            totals[name] = totals.get(name, 0) + float(value)
    return totals


class CacheRun(runtime.BenchmarkRun):
    def run_case(self, case, repeat, measured, seed):
        if not measured:
            return super().run_case(case, repeat, measured, seed)

        if case['name'] == 'cold-c16':
            runtime.http(self.args.base_url, '/reset_prefix_cache', 'POST')
        before = counters(self.args.base_url)
        # The paired requests use identical seeds and deterministic prompt order.
        super().run_case(case, repeat, measured, self.suite['seed'] + repeat)
        time.sleep(2)
        after = counters(self.args.base_url)
        delta = {name: after[name] - before.get(name, 0) for name in after}
        queries, hits = (delta.get(name) for name in COUNTERS[:2])
        row = self.state['cases'][-1]
        row['server_counters'] = {'before': before, 'after': after, 'delta': delta}
        row['prefix_cache_hit_pct'] = 100 * hits / queries if queries and hits is not None else None
        self.publish()


if __name__ == '__main__':
    runtime.BenchmarkRun = CacheRun
    runtime.main()
