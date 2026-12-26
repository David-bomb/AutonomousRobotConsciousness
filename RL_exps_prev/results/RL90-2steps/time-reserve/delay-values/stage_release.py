"""Publish the signed ordinary runtime before the independent outcome files are available."""
import json,os,shutil
from pathlib import Path
from banks_delay import HERE,SUITE,digest,save
DST=SUITE/'time-reserve/delay-values'
def main():
    frozen=HERE/'freeze.json';f=json.loads(frozen.read_bytes());heads=('seal.json','zero-seal.json');names=[*f['runtime'],'freeze.json','selection.json','zero-selection.json',*heads];DST.mkdir(parents=True,exist_ok=True)
    if (DST/'freeze.json').exists() and digest(DST/'freeze.json')!=digest(frozen):raise RuntimeError('Destination already holds a different sealed release')
    for name in names:
        assert Path(name).name==name;src=HERE/name;to=DST/name;sha=digest(src)
        if not to.exists() or digest(to)!=sha:
            tmp=to.with_suffix(to.suffix+'.partial');shutil.copy2(src,tmp);os.replace(tmp,to)
        assert digest(to)==sha
    checked={}
    for name in heads:
        ff=json.loads((DST/name).read_bytes())['files']
        for rel,sha in ff.items():assert digest((DST/rel).resolve())==sha,(name,rel)
        checked[name]=len(ff)
    save(HERE/'runtime-export.json',dict(destination=str(DST),freeze=digest(frozen),published_files=len(names),verified_transitive_files=checked));shutil.copy2(HERE/'runtime-export.json',DST/'runtime-export.json');print('published',digest(frozen),checked,flush=True)
if __name__=='__main__':main()
