from pathlib import Path
import json, hashlib, subprocess, sys
HERE = Path(__file__).resolve().parent

def read(stage):
    return json.loads((HERE / stage / 'summary.json').read_bytes())

def rank(k, stats):
    return (stats[k]['outcomes'].get('SUCCESS', 0), stats[k]['both'], -stats[k]['changed'], k)

def main():
    s = read('reserved80')
    chosen = [max([k for k in s if k.startswith(prefix)], key=lambda k: rank(k, s)) for prefix in ('family', 'site', 'probe')]
    ids = ['control', 'jointPlan', *chosen]
    (HERE / 'selection-for-sequence.json').write_text(json.dumps({'ids': ids, 'original_results': {k: rank(k, s) for k in ids}, 'input': hashlib.sha256((HERE / 'reserved80/summary.json').read_bytes()).hexdigest()}, indent=2), encoding='utf8')
    print('fresh sequence candidates', ids, flush=True)
    subprocess.run([sys.executable, '-B', str(HERE / 'physical.py'), 'sequence', '50', '100', '--ids', ','.join(ids), '--store', 'sequence-select100'], check=True)
if __name__ == '__main__':
    main()
