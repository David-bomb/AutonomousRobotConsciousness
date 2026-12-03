"""Install byte-verified artifacts only in the assigned external experiment directory."""
from pathlib import Path
import json,shutil,sys
from es_banks import HERE,DEST,sha
def main():
    mode=sys.argv[1];assert mode in ['freeze','complete'];DEST.mkdir(parents=True,exist_ok=True)
    seal=json.loads((HERE/'seal.json').read_bytes());freeze=json.loads((HERE/'freeze.json').read_bytes())
    names=set(freeze['files'])|{'seal.json','freeze.json','generation-proof.json','multiple-decisions.md','build_public.cmd'}|{n for n in seal['extra_train'] if Path(n).name==n}
    if mode=='complete':names|=set(json.loads((HERE/'artifact-index.json').read_bytes())['files'])|{'artifact-index.json','submission.json'}
    for n in sorted(names):
        assert Path(n).name==n
        src=HERE/n;dst=DEST/n
        if not dst.exists():shutil.copyfile(src,dst)
        assert sha(src)==sha(dst)
    assert all(sha((DEST/n).resolve())==h for n,h in seal['files'].items())
    assert all(sha((DEST/n).resolve())==h for n,h in seal['extra_train'].items())
    print('verified',len(names),'files; seal',sha(DEST/'seal.json'),flush=True)
if __name__=='__main__':main()
