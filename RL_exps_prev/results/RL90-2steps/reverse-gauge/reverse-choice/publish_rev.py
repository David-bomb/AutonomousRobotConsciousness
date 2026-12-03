"""Install only the registered reverse-choice experiment under its named external results directory."""
from pathlib import Path
import json,shutil,sys
from rev_banks import HERE,DEST,sha
def main():
    mode=sys.argv[1];assert mode in ('freeze','complete');DEST.mkdir(parents=True,exist_ok=True)
    names={'rev_policy.py','weights.json','seal.json','freeze.json','registration.json','selection-lock.json','bank-registration.json','generation-proof.json','fit.json','terminal-model.json'}
    if mode=='complete':names|=set(json.loads((HERE/'artifact-index.json').read_bytes())['files'])|{'artifact-index.json','submission.json'}
    for n in sorted(names):
        assert Path(n).name==n;source=HERE/n;dest=DEST/n
        if not dest.exists():shutil.copyfile(source,dest)
        assert sha(dest)==sha(source),n
    seal=json.loads((DEST/'seal.json').read_bytes());assert all(sha((DEST/f).resolve())==h for f,h in seal['files'].items())
    print('installed',len(names),'seal',sha(DEST/'seal.json'),flush=True)
if __name__=='__main__':main()
