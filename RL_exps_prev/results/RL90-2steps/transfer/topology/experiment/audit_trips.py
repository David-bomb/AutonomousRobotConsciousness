"""Check action histories against an independent integer resource ledger and grid law."""
from pathlib import Path
from itertools import islice
from collections import Counter
import json, os
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('DIPLOM_ROOT', 'C:/Users/David/University/Diplom')) / 'results/E-0016'
DELTAS = [(0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, 1), (-1, -1)]

def bank(file, cap=None):
    with (ROOT / file).open(encoding='utf8') as r:
        return [json.loads(s) for s in islice(r, cap)]

def replay(row, trip):
    g = row['grid']
    w = len(g[0])
    h = len(g)
    pos = next(((x, y) for y, line in enumerate(g) for x, c in enumerate(line) if c == 'A'))
    f = row['fuel']
    hp = row['health']
    first = None
    seen = set()
    state = 'RUNNING'
    acts = trip['actions']
    for n, v in enumerate(acts, 1):
        assert state == 'RUNNING', (row['name'], n, state)
        dx, dy = DELTAS[int(v)]
        x, y = pos
        nx, ny = (x + dx, y + dy)
        assert 0 <= nx < w and 0 <= ny < h and (g[ny][nx] != '#') and (not (dx and dy) or (g[y][nx] != '#' and g[ny][x] != '#')), (row['name'], n, pos, v)
        pos = (nx, ny)
        c = g[ny][nx]
        f = 100 if c == 'F' else f - 1
        hp = 100 if c == 'R' else hp - int(n % 2 == 0)
        if c in 'FR':
            seen.add(c)
            first = first or [n, c]
        if c == 'B':
            state = 'SUCCESS'
        elif f == 0:
            state = 'EMPTY'
        elif hp == 0:
            state = 'BROKEN'
        elif n >= 8 * w * h:
            state = 'LIMIT'
    assert state == trip['outcome'] and first == trip['first'] and ((len(seen) == 2) == trip['both']) and ([list(pos), f, hp] == trip['end']), (row['name'], first, trip, state, pos)
    return len(acts)

def main():
    allrows = bank('sequence/spatial/large.jsonl', 8000) + bank('data/train.jsonl') + bank('sequence/train.jsonl')
    stages = ['control96', 'initial96', 'fitted96', 'sequence-primary100', 'sequence-primary-next100', 'reserved80', 'sequence-select100', 'terminal320', 'loop48']
    if (HERE / 'final-freeze.json').exists() and (HERE / 'dev-final/summary.json').exists():
        allrows += bank('data/dev.jsonl')
        stages.append('dev-final')
    lookup = {r['name']: r for r in allrows}
    report = {}
    for stage in stages:
        folder = HERE / stage
        counts = Counter()
        policy = {}
        if not (folder / 'bank.json').exists() or (stage != 'terminal320' and (not (folder / 'summary.json').exists())):
            continue
        reg = json.loads((folder / 'bank.json').read_bytes())
        for name, geometry in reg['maps']:
            f = folder / (name + '.json')
            if not f.exists():
                assert stage == 'terminal320'
                continue
            obj = json.loads(f.read_bytes())
            row = lookup[name]
            assert row['geometry'] == geometry == obj['geometry']
            counts['maps'] += 1
            if stage == 'terminal320':
                trips = {'control': obj['control']}
                for i, b in enumerate(obj['branches']):
                    t = b['t']
                    assert b['result']['actions'][:t] == obj['control']['actions'][:t] and b['result']['actions'][t] == str(b['alternative']) and (obj['control']['actions'][t] == str(b['base']))
                    trips[f'branch{i}'] = b['result']
            else:
                trips = obj['results']
                assert list(trips) == reg['ids']
            for k, trip in trips.items():
                counts['actions'] += replay(row, trip)
                counts['trips'] += 1
                policy.setdefault(k, Counter())[trip['outcome']] += 1
        report[stage] = {'counts': dict(counts), 'outcomes': {k: dict(v) for k, v in policy.items()}}
    total = {key: sum((z['counts'][key] for z in report.values())) for key in ('maps', 'trips', 'actions')}
    (HERE / 'replay-audit.json').write_text(json.dumps({'stages': report, 'total': total, 'collisions': 0, 'source': 'fresh decimal integer replay of every recorded action with two-action wear, legal diagonals, service restoration and original simulator precedence'}, indent=2), encoding='utf8')
    print(total)
if __name__ == '__main__':
    main()
