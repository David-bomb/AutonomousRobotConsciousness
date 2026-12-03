from itertools import islice
import hashlib, json
from pathlib import Path
import os
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('DIPLOM_ROOT', 'C:/Users/David/University/Diplom')) / 'results/E-0016'

def canonical(grid):
    g = [''.join(('#' if c == '#' else '.' for c in row)) for row in grid]
    v = []
    for k in range(4):
        v.extend(['\n'.join(g), '\n'.join(g[::-1])])
        g = [''.join(row) for row in zip(*g[::-1])]
    return hashlib.sha256(min(v).encode()).hexdigest()
sets = {}
summary = {}
for name, file, n in [('large', 'sequence/spatial/large.jsonl', 8000), ('original', 'data/train.jsonl', 800), ('sequence', 'sequence/train.jsonl', 1600)]:
    with (ROOT / file).open(encoding='utf8') as stream:
        rows = [json.loads(s) for s in islice(stream, n)]
        values = {canonical(r['grid']) for r in rows}
        assert len(values) == len(rows) and values == {r['geometry'] for r in rows}
        sets[name] = values
        summary[name] = len(values)
summary['overlaps'] = {f'{x}/{y}': len(sets[x] & sets[y]) for x in sets for y in sets if x < y}
assert not any(summary['overlaps'].values())
(HERE / 'banks-checked.json').write_text(json.dumps(summary), encoding='utf8')
print(summary)
