"""Publish only the named experiment, verify every copied digest and both transitive runtime seals."""
import argparse,json,shutil
from pathlib import Path
from banks_delay import HERE,SUITE,digest,save
DST=SUITE/'time-reserve/delay-values'
def manifest():
    ignore={'delivery.json','export-check.json','submitted.json'}
    fs=[p for p in HERE.iterdir() if p.is_file() and p.suffix in {'.py','.cmd','.cpp','.dll','.pt','.json','.jsonl','.txt','.md'} and p.name not in ignore]
    for d in HERE.iterdir():
        if d.is_dir() and (d.name in {'fresh','extra','data','onpolicy','extra-proposals'} or d.name.startswith('runs-')):fs.extend(p for p in d.iterdir() if p.suffix in {'.json','.jsonl','.npz'} and p.is_file())
    save(HERE/'delivery.json',dict(destination=str(DST),count=len(fs),bytes=sum(p.stat().st_size for p in fs),files={p.relative_to(HERE).as_posix():digest(p) for p in sorted(fs)},derived_not_shipped=['encoded','pair-encoded','extra-encoded'],regenerate_derived='prepare_delay.py, make_pair_data.py and query_proposals.py'))
def copy_export():
    d=json.loads((HERE/'delivery.json').read_bytes());assert Path(d['destination']).resolve()==DST.resolve();files={**d['files'],'delivery.json':digest(HERE/'delivery.json')};DST.mkdir(parents=True,exist_ok=True)
    for rel,sha in files.items():
        src=(HERE/rel).resolve();to=(DST/rel).resolve();assert src.is_relative_to(HERE.resolve()) and to.is_relative_to(DST.resolve()) and digest(src)==sha
        to.parent.mkdir(parents=True,exist_ok=True)
        if not to.exists() or digest(to)!=sha:shutil.copy2(src,to)
        assert digest(to)==sha
    for seal in ('seal.json','zero-seal.json'):
        with (DST/seal).open('rb') as f:r=json.load(f)
        for rel,h in r['files'].items():assert digest((DST/rel).resolve())==h,(seal,rel)
    save(HERE/'export-check.json',dict(destination=str(DST),verified_files=len(files),manifest=digest(HERE/'delivery.json'),total_bytes=d['bytes'],verified_transitive_seals=True));shutil.copy2(HERE/'export-check.json',DST/'export-check.json')
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('manifest','copy','cold'));a=p.parse_args()
    if a.stage=='manifest':manifest()
    elif a.stage=='copy':copy_export()
    else:
        from cold_delay import main as cold
        cold();manifest();copy_export()
if __name__=='__main__':main()
