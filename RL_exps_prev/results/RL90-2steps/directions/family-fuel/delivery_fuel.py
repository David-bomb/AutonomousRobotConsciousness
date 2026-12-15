"""Manifest and verify the canonical copy, including original training snapshots and all full routes."""
import argparse,hashlib,json,shutil
from pathlib import Path
from banks import HERE,SUITE,digest,save
DST=SUITE/'directions/family-fuel'
def materials():
    top={'.py','.pt','.cpp','.dll','.cmd','.json','.jsonl','.md','.txt'};files=[p for p in HERE.iterdir() if p.is_file() and p.suffix in top and p.name not in {'delivery.json','submitted.json','export-check.json'}]
    files.extend(p for d in ['data','encoded'] for p in (HERE/d).glob('*.npz'))
    return sorted(files)
def main():
    a=argparse.ArgumentParser();a.add_argument('action',choices=['manifest','export','verify']);action=a.parse_args().action
    if action=='manifest':
        pp=materials();save(HERE/'delivery.json',dict(destination=str(DST),n=len(pp),bytes=sum(p.stat().st_size for p in pp),files={p.relative_to(HERE).as_posix():digest(p) for p in pp}));return
    m=json.loads((HERE/'delivery.json').read_bytes());fs={**m['files'],'delivery.json':digest(HERE/'delivery.json')}
    if action=='export':
        DST.mkdir(parents=True,exist_ok=True)
        for n,h in fs.items():
            source=HERE/n;to=DST/n;assert digest(source)==h;to.parent.mkdir(exist_ok=True,parents=True)
            if not to.exists() or digest(to)!=h:shutil.copy2(source,to)
    for n,h in fs.items():assert digest(DST/n)==h,n
    if action=='export':
        check=dict(n=len(fs),bytes=sum((DST/n).stat().st_size for n in fs),verified='SHA-256 of every archived file after copy',manifest=fs['delivery.json']);save(HERE/'export-check.json',check);shutil.copy2(HERE/'export-check.json',DST/'export-check.json')
    print('verified',len(fs),DST,flush=True)
if __name__=='__main__':main()
