import json, hashlib
from pathlib import Path
p = Path(__file__).resolve().parent
d = p / 'terminal320'
plan = json.loads((d / 'bank.json').read_bytes())
records = [json.loads(f.read_bytes()) for f in sorted(d.glob('spatial-*.json'))]
out = {'planned': len(plan['maps']), 'completed': len(records), 'physical_forced_first': sum((len(r['branches']) for r in records)), 'rescues': sum((r['control']['outcome'] != 'SUCCESS' and b['result']['outcome'] == 'SUCCESS' for r in records for b in r['branches'])), 'regressions': sum((r['control']['outcome'] == 'SUCCESS' and b['result']['outcome'] != 'SUCCESS' for r in records for b in r['branches'])), 'reason': 'Collection intentionally stopped after the current completed files to prioritize prespecified independent transfer. The 62 completed cases and every executed continuation are retained. This diagnostic does not enter candidate selection.', 'maps': [[r['name'], r['geometry'], len(r['branches'])] for r in records]}
(p / 'terminal-partial.json').write_text(json.dumps(out, indent=2), encoding='utf8')
print({k: v for k, v in out.items() if k != 'maps'})
