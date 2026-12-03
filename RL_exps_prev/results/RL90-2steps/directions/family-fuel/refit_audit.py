"""Rerun the matched original training in an isolated work directory and compare every parameter."""
import json,shutil
from pathlib import Path
from banks import HERE,LAB,save,digest
import training
def main():
    dst=LAB/'projects/diplom-rl90-directions/work/family-fuel/attempt-1/independent-refit';dst.mkdir(exist_ok=True,parents=True);f=json.loads((HERE/'fit.json').read_bytes());files=[HERE/'encoded'/n for n in f['sources']];shutil.copy2(HERE/'spatial-init.pt',dst/'spatial-init.pt');training.HERE=dst;training.train(training.load(files),files,f['epochs'],f['batch']);out={}
    for name in ('family','ordinary'):
        old=training.torch.load(HERE/(name+'.pt'),map_location='cpu',weights_only=True)['state'];new=training.torch.load(dst/(name+'.pt'),map_location='cpu',weights_only=True)['state'];assert old.keys()==new.keys();errs={k:float((new[k]-old[k]).abs().max()) for k in old};out[name]=dict(tensors=len(errs),matching=sum(x==0 for x in errs.values()),largest=max(errs.values()),serialized_reference=digest(HERE/(name+'.pt')),serialized_refit=digest(dst/(name+'.pt')))
    f2=json.loads((dst/'fit.json').read_bytes());save(HERE/'refit-check.json',dict(reference=digest(HERE/'fit.json'),independent_fit=digest(dst/'fit.json'),same_recorded_loss=f2['history']==f['history'],same_clusters=f2['pseudo']==f['pseudo'],weights=out));print('refit',out,flush=True)
if __name__=='__main__':main()
