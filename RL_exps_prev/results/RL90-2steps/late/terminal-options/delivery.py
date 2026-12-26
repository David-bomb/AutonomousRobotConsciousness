"""Build, mirror and byte-verify the authorized research archive."""
from hashlib import sha256
import argparse,json,shutil
from banks import HERE,SUITE,save
DEST=SUITE/'late/terminal-options'
def digest(p):
    with p.open('rb') as f:return sha256(f.read()).hexdigest()
def select():
    return {f.name:dict(sha256=digest(f),bytes=f.stat().st_size) for f in sorted(HERE.iterdir()) if f.is_file() and f.suffix in ('.py','.cpp','.dll','.cmd','.json','.jsonl','.npz','.pt','.md','.zip') and f.name not in ('delivery.json','export-check.json')}
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['manifest','copy']);a=p.parse_args()
    if a.mode=='manifest':
        obj=dict(destination=str(DEST),files=select());save(HERE/'delivery.json',obj);print(len(obj['files']),sum(q['bytes'] for q in obj['files'].values()),flush=True);return
    manifest=json.loads((HERE/'delivery.json').read_bytes());assert DEST.resolve()==(SUITE/'late/terminal-options').resolve() and str(DEST)==manifest['destination'];DEST.mkdir(exist_ok=True,parents=True)
    for name,info in manifest['files'].items():
        assert (HERE/name).parent==HERE and digest(HERE/name)==info['sha256'];f=DEST/name
        if not f.exists() or digest(f)!=info['sha256']:shutil.copy2(HERE/name,f)
        assert digest(f)==info['sha256']
    shutil.copy2(HERE/'delivery.json',DEST/'delivery.json');assert digest(HERE/'delivery.json')==digest(DEST/'delivery.json')
    save(HERE/'export-check.json',dict(files=len(manifest['files']),bytes=sum(q['bytes'] for q in manifest['files'].values()),manifest=digest(DEST/'delivery.json'),all_equal=True,destination=str(DEST)))
    shutil.copy2(HERE/'export-check.json',DEST/'export-check.json');print('all equal',len(manifest['files']),digest(DEST/'delivery.json'),flush=True)
if __name__=='__main__':main()
