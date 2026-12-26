"""Mirror only this study's own immutable artifacts, verifying each SHA-256 after copying."""
import argparse,hashlib,json,shutil
from pathlib import Path
P=Path(__file__).resolve().parent;DIP=Path('C:/Users/David/University/Diplom');DST=DIP/'results/RL90-2steps/belief-rollout/closed-loop-worlds'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def provenance():
    keys=['maze/environment.py','maze/grid.py','maze/memory.py','maze/interface.py','maze/levels.py','results/RL90-2steps/wave9/seal.json','results/RL90-2steps/directions/family-fuel/seal.json','results/RL90-2steps/directions/family-fuel/selection.json','results/RL90-2steps/directions/family-fuel/fuel_entry.py','results/RL90-2steps/directions/family-fuel/parent_fuel.py']
    hashes={k:sha(DIP/k) for k in keys}
    for loc in [DIP/keys[5],DIP/keys[6]]:
        seal=json.loads(loc.read_bytes())
        for rel,h in seal['files'].items():
            path=(loc.parent/rel).resolve();assert path.is_relative_to(DIP) and sha(path)==h
            hashes[path.relative_to(DIP).as_posix()]=h
    write(P/'runtime-provenance.json',dict(root=str(DIP),files=hashes,capability='Imagined W9 closed-loop actions receive only ordinary Observation + two previous service gauges'))
def manifest():
    provenance()
    ignore={'delivery.json','export-check.json','submitted.json'}
    extensions={'.py','.cmd','.cpp','.inc','.h','.dll','.bin','.json','.jsonl','.zip','.md','.txt'}
    files=[f for f in P.rglob('*') if f.is_file() and f.name not in ignore and f.suffix in extensions and '__pycache__' not in f.parts]
    write(P/'delivery.json',dict(destination=str(DST),files={f.relative_to(P).as_posix():sha(f) for f in sorted(files)},bytes=sum(f.stat().st_size for f in files)))
def publish():
    m=json.loads((P/'delivery.json').read_bytes());assert Path(m['destination']).resolve()==DST.resolve()
    targets=dict(m['files']);targets['delivery.json']=sha(P/'delivery.json')
    for rel,h in targets.items():
        src=(P/rel).resolve();dest=(DST/rel).resolve();assert src.is_relative_to(P.resolve()) and dest.is_relative_to(DST.resolve()) and sha(src)==h
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists() or sha(dest)!=h:shutil.copy2(src,dest)
        assert sha(dest)==h
    transitive=json.loads((DST/'seal.json').read_bytes())['files']
    for rel,h in transitive.items():
        path=(DST/rel).resolve();assert path.is_relative_to(DIP.resolve()) and sha(path)==h
    write(P/'export-check.json',dict(destination=str(DST),manifest=targets['delivery.json'],verified_files=len(targets),transitive_files=len(transitive),bytes=m['bytes']))
    shutil.copy2(P/'export-check.json',DST/'export-check.json')
    assert sha(DST/'export-check.json')==sha(P/'export-check.json')
    print('verified',len(targets),m['bytes'],targets['delivery.json'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('manifest','copy'));a=p.parse_args();(manifest if a.stage=='manifest' else publish)()
