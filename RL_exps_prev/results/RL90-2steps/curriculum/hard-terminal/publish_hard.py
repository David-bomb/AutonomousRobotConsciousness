"""Copy only registered immutable files under the assigned external results directory."""
import json,shutil,sys
from hard_banks import HERE,RUN,sha
def main():
    mode=sys.argv[1];assert mode in ('freeze','complete');dest=RUN/'curriculum/hard-terminal'
    dest.mkdir(parents=True,exist_ok=True);fr=json.loads((HERE/'freeze.json').read_bytes())
    names={'hard_policy.py','freeze.json','seal.json','selection-lock.json','selection-lock-v2.json','selection-lock-final.json','cohort-amendment-20261128T104608Z.json','seed-amendment.json','scale-amendment.json','plan.json','physical-budget.json','physical-budget-v2.json','banks.json','fit.json'}
    names.update(v['file'] for v in fr['arms'].values());names.update(k+'-seal.json' for k in fr['arms'] if k!=fr['primary'])
    if mode=='complete':names|=set(json.loads((HERE/'artifact-index.json').read_bytes())['files'])|{'artifact-index.json','submission.json'}
    for n in sorted(names):
        assert n==str(__import__('pathlib').Path(n).name);p=HERE/n;out=dest/n
        if not out.exists():shutil.copyfile(p,out)
        assert sha(p)==sha(out),n
    for k in fr['arms']:
        z=json.loads((dest/('seal.json' if k==fr['primary'] else k+'-seal.json')).read_bytes())
        assert all(sha((dest/f).resolve())==h for f,h in z['files'].items())
    print('installed',len(names),sha(dest/'seal.json'),flush=True)
if __name__=='__main__':main()
