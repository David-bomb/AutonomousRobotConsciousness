from pathlib import Path
from itertools import islice
from collections import Counter
import os, json, struct, hashlib
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('DIPLOM_ROOT', 'C:/Users/David/University/Diplom'))
FAMILIES = ['corridors', 'branching', 'loops', 'rooms']
source = ROOT / 'results/E-0016/sequence/spatial/large.jsonl'
counts = Counter()
hashes = []
margin = Counter()
outfile = HERE / 'maps.bin'
with source.open(encoding='utf8') as s, outfile.with_suffix('.tmp').open('wb') as dst:
    dst.write(b'TOP3' + struct.pack('<I', 8000))
    for line in islice(s, 8000):
        r = json.loads(line)
        g = r['grid']
        w = len(g[0])
        h = len(g)
        family = FAMILIES.index(r['family'])
        tier = int(r['tier'][-1]) - 1
        bitmap = bytes((int(c != '#') for row in g for c in row))
        dst.write(bytes([w, h, family, tier]) + bitmap)
        counts[family, tier] += 1
        margin[tier, r['first_witness_margin'], r['second_witness_margin']] += 1
        hashes.append(r['geometry'])
assert len(set(hashes)) == 8000
outfile.with_suffix('.tmp').replace(outfile)
(HERE / 'prior-training.json').write_text(json.dumps({'source': 'E-0016/sequence/spatial/large.jsonl[:8000]', 'maps': len(hashes), 'family_tier': [[*k, v] for k, v in sorted(counts.items())], 'margin_histogram': [[*k, v] for k, v in sorted(margin.items())], 'digest': hashlib.sha256(outfile.read_bytes()).hexdigest(), 'geometries': hashes}, separators=(',', ':')), encoding='utf8')
print(outfile.stat().st_size, counts)
with outfile.open('rb') as src, (HERE / 'maps6400.bin').open('wb') as dst:
    src.read(8)
    dst.write(b'TOP3' + struct.pack('<I', 6400))
    for i in range(6400):
        hdr = src.read(4)
        dst.write(hdr + src.read(hdr[0] * hdr[1]))
