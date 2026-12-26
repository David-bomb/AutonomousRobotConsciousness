"""Seal and mirror only this study's verified diagnostic package."""
import argparse,os,shutil
from base import *
def manifest():
    parent=RUN/'wave9/seal.json';deps={}
    for name,expected in read(parent)['files'].items():
        f=(parent.parent/name).resolve();assert f.is_relative_to(DIP.resolve()) and sha(f)==expected
        deps[os.path.relpath(f,DEST).replace('\\','/')]=expected
    for f in (parent,RUN/'wave9/selection.json',RUN/'wave9/first_combined.py'):deps[os.path.relpath(f,DEST).replace('\\','/')]=sha(f)
    for n in ('entry.py','frontier.py','frontier.dll','selection.json','topology.json','wave9.json'):deps[n]=sha(P/n)
    write(P/'seal.json',dict(entry='entry.py',loader='load(config_bytes).scores(view)',policies={'bounded diagnostic':'selection.json','matched topology':'topology.json','wave9':'wave9.json'},
       episode='New policy instance per map, preceding F and R real readings only.',files=deps,state='geometry only; no qualification',gate=read(P/'natural-summary.json')['physical_training_trigger']))
    ignored={'delivery.json','export-check.json','published-smoke.json','submitted.json'}
    files=[f for f in P.rglob('*') if f.is_file() and f.name not in ignored and f.suffix in ('.py','.cpp','.dll','.cmd','.json','.jsonl','.txt','.md','.zip') and '__pycache__' not in f.parts]
    write(P/'delivery.json',dict(destination=str(DEST),files={f.relative_to(P).as_posix():sha(f) for f in sorted(files)},bytes=sum(f.stat().st_size for f in files)))
def copy():
    m=read(P/'delivery.json');assert Path(m['destination']).resolve()==DEST.resolve()
    targets={**m['files'],'delivery.json':sha(P/'delivery.json')}
    for rel,val in targets.items():
        f=(P/rel).resolve();s=(DEST/rel).resolve();assert f.is_relative_to(P.resolve()) and s.is_relative_to(DEST.resolve()) and sha(f)==val
        s.parent.mkdir(exist_ok=True,parents=True)
        if not s.exists() or sha(s)!=val:shutil.copy2(f,s)
        assert sha(s)==val
    d=read(DEST/'seal.json')['files']
    for rel,val in d.items():
        f=(DEST/rel).resolve();assert f.is_relative_to(DIP.resolve()) and sha(f)==val
    write(P/'export-check.json',dict(destination=str(DEST),manifest=targets['delivery.json'],verified_files=len(targets),dependencies=len(d),bytes=m['bytes']))
    shutil.copy2(P/'export-check.json',DEST/'export-check.json');assert sha(P/'export-check.json')==sha(DEST/'export-check.json')
    print('verified',len(targets),len(d),m['bytes'],targets['delivery.json'])
def smoke():
    f=P/'published-smoke.json';assert read(f)['passed'] and read(f)['manifest']==sha(DEST/'delivery.json')
    shutil.copy2(f,DEST/f.name);assert sha(f)==sha(DEST/f.name)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('manifest','copy','smoke'));m=a.parse_args().stage;{'manifest':manifest,'copy':copy,'smoke':smoke}[m]()
