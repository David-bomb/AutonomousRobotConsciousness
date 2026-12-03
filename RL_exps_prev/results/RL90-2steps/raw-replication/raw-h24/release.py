"""Create the dependency seal, copy the study to its assigned Diplom directory, and verify each file."""
import argparse,json,os,shutil
from common_run import *
def seal():
    src=read(OLD/'seal.json');trans={}
    for rel,h in src['files'].items():
        f=(OLD/rel).resolve();assert f.is_relative_to(DIP.resolve()) and sha(f)==h
        trans[os.path.relpath(f,DST).replace('\\','/')]=h
    for n in ('delivery.json','freeze.json','seal.json'):
        f=OLD/n;trans[os.path.relpath(f,DST).replace('\\','/')]=sha(f)
    frozen=read(P/'freeze.json')
    for f,z in frozen['files'].items():assert sha(P/f)==z['sha256'];trans[f]=z['sha256']
    qualification=read(P/'confirmation-results.json')['passed'] if (P/'confirmation-results.json').exists() else False
    write(P/'seal.json',dict(entry='entry.py',loader='load(selection_bytes)',weights='selection.json',selected='raw-H24',other_modes=frozen['modes'],
          output='scores(view) eight action values in standard Move enumeration',reset='new entry.load for every distinct physical start',
          files=trans,freeze=sha(P/'freeze.json'),primary_passed=read(P/'primary-results.json')['passed'],qualified=qualification))
def manifest():
    seal();ignore={'delivery.json','published-smoke.json','export-check.json','submitted.json'}
    files=[f for f in P.rglob('*') if f.is_file() and f.suffix in {'.json','.txt','.py','.md','.jsonl'} and f.name not in ignore and '__pycache__' not in f.parts]
    write(P/'delivery.json',dict(destination=str(DST),files={f.relative_to(P).as_posix():sha(f) for f in sorted(files)},bytes=sum(f.stat().st_size for f in files)))
def copy():
    m=read(P/'delivery.json');assert Path(m['destination']).resolve()==DST.resolve();targets={**m['files'],'delivery.json':sha(P/'delivery.json')}
    for rel,h in targets.items():
        src=(P/rel).resolve();dest=(DST/rel).resolve();assert src.is_relative_to(P.resolve()) and dest.is_relative_to(DST.resolve()) and sha(src)==h
        dest.parent.mkdir(exist_ok=True,parents=True)
        if not dest.exists() or sha(dest)!=h:shutil.copy2(src,dest)
        assert sha(dest)==h
    deps=read(DST/'seal.json')['files']
    for rel,h in deps.items():
        f=(DST/rel).resolve();assert f.is_relative_to(DIP.resolve()) and sha(f)==h
    write(P/'export-check.json',dict(destination=str(DST),manifest=targets['delivery.json'],verified_files=len(targets),dependencies=len(deps),bytes=m['bytes']))
    shutil.copy2(P/'export-check.json',DST/'export-check.json');print('published',len(targets),len(deps),targets['delivery.json'])
def send_smoke():
    f=P/'published-smoke.json';assert read(f)['passed'] and read(f)['manifest']==sha(DST/'delivery.json')
    shutil.copy2(f,DST/f.name);assert sha(f)==sha(DST/f.name)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('manifest','copy','send-smoke'));a=p.parse_args()
    {'manifest':manifest,'copy':copy,'send-smoke':send_smoke}[a.stage]()
