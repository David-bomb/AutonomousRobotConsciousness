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

