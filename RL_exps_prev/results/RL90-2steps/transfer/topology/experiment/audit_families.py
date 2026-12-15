from pathlib import Path
from collections import Counter
import json
import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--source', default='family-examples')
ap.add_argument('--output', default='families-audit.json')
a = ap.parse_args()
p = Path(__file__).resolve().parent
rows = json.loads((p / a.source / 'examples.json').read_bytes())
counts = Counter()
witness = {}
for r in rows:
    for e in r['examples']:
        g = e['grid']
        w = len(g[0])
        h = len(g)
        fam = e['family']
        counts[f'worlds_{fam}'] += 1
        road = lambda x, y: g[y][x] != '#'
        cells = sum((c != '#' for row in g for c in row))
        odd = (w - 1) // 2 * ((h - 1) // 2)
        ee = [(x, y) for y in range(2, h - 1, 2) for x in range(2, w - 1, 2) if road(x, y)]
        assert all((road(x, y) for y in range(1, h - 1, 2) for x in range(1, w - 1, 2)))
        if fam < 2:
            assert not ee and cells == 2 * odd - 1
            counts['exact_tree_size'] += 1
        if fam == 3:
            ok = True
            for x, y in ee:
                cx = x + (1 if x % 4 == 2 else -1)
                cy = y + (1 if y % 4 == 2 else -1)
                ok &= 3 <= cx < w - 3 and 3 <= cy < h - 3 and all((road(cx + i, cy + j) for i in (-1, 0, 1) for j in (-1, 0, 1)))
            counts['valid_room_blocks'] += ok
            if not ok:
                witness.setdefault('room', dict(name=r['name'], sha256=e['sha256']))
        if fam == 2:
            supported = all((road(x - 1, y) and road(x + 1, y) or (road(x, y - 1) and road(x, y + 1)) for x, y in ee))
            size = cells == 2 * odd - 1 + w * h // 30
            counts['loop_opposite_support'] += supported
            counts['loop_exact_size'] += size
            if not size or not supported:
                witness.setdefault('loop', dict(name=r['name'], sha256=e['sha256'], size=cells, generated_size=2 * odd - 1 + w * h // 30, opposites=supported))
(p / a.output).write_text(json.dumps({'counts': dict(counts), 'examples': witness}, indent=2), encoding='utf8')
print(dict(counts), witness)
