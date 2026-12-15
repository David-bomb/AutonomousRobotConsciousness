from pathlib import Path
import shutil, json, hashlib, sys, subprocess
HERE = Path(__file__).resolve().parent

def main():
    original = json.loads((HERE / 'reserved80/summary.json').read_bytes())
    fresh = json.loads((HERE / 'sequence-select100/summary.json').read_bytes())
    primary = 'jointPlan'
    base = 'control'
    wins = lambda s, k: s[k]['outcomes'].get('SUCCESS', 0)
    eligible = [k for k in fresh if k not in (primary, base) and wins(original, k) > wins(original, base) and (wins(fresh, k) >= wins(fresh, primary) + 2) and (wins(fresh, k) > wins(fresh, base))]
    final = max(eligible, key=lambda k: (wins(fresh, k), fresh[k]['both'], -fresh[k]['changed'], k)) if eligible else primary
    dependency = {'family': ('family.dll',), 'site': ('station.dll', 'station.npz', 'station_model.py'), 'probe': ('probe.dll',)}
    source = HERE / 'freeze-joint'
    if final != primary:
        source = HERE / 'freeze-secondary'
        source.mkdir(exist_ok=True)
        group = next((k for k in dependency if final.startswith(k)))
        names = ['topology.py', 'common.py', 'maps.bin', *dependency[group]]
        for k in names:
            shutil.copy2(HERE / k, source / k)
        (source / 'weights.json').write_text(json.dumps({'name': final}), encoding='utf8')
        reg = {'candidate': final, 'source': 'reserved original80 and separate sequence100', 'files': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(source.iterdir()) if f.name != 'seal.json'}}
        (source / 'seal.json').write_text(json.dumps(reg, indent=2), encoding='utf8')
    reg = {'candidate': final, 'frozen': source.name, 'seal': hashlib.sha256((source / 'seal.json').read_bytes()).hexdigest(), 'original_nomination': hashlib.sha256((HERE / 'freeze-joint/seal.json').read_bytes()).hexdigest(), 'eligible_secondary': eligible, 'training': {stage: hashlib.sha256((HERE / stage / 'summary.json').read_bytes()).hexdigest() for stage in ['control96', 'initial96', 'fitted96', 'sequence-primary100', 'sequence-primary-next100', 'reserved80', 'sequence-select100']}, 'rule': hashlib.sha256((HERE / 'final-rule.json').read_bytes()).hexdigest(), 'dev_seen': False}
    (HERE / 'final-freeze.json').write_text(json.dumps(reg, indent=2), encoding='utf8')
    print('frozen', reg['candidate'], reg['seal'], flush=True)
    subprocess.run([sys.executable, '-B', str(HERE / 'frozen_dev.py')], check=True)
if __name__ == '__main__':
    main()
