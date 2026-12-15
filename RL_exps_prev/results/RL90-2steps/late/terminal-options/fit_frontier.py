"""Select and perturb coherent route objectives using only complete fit starts."""
import json
from banks import HERE,save
from common import np
from trials import configuration,summary

def main():
    unique={}
    for f in ('full-option-fit','option-paired'):
        path=HERE/(f+'.jsonl')
        if path.exists():
            for row in map(json.loads,path.read_bytes().splitlines()):unique.setdefault(row['geometry'],row)
    rows=list(unique.values());tables=summary(rows);save(HERE/'full-option-fit.snapshot-summary.json',tables)
    raw={name:(d['all']['rescued']-1.7*d['all']['lost']) for name,d in tables.items() if name.startswith('frontier-')}
    elite=sorted(raw,key=lambda n:(raw[n],tables[n]['all']['rescued'],-tables[n]['all']['changes']),reverse=True)[:3]
    weights=np.asarray([configuration(n)['weights'] for n in elite]);weights=weights/weights.sum(1)[:,None];rng=np.random.default_rng(791128489)
    menu={}
    for i,key in enumerate(elite):menu['routefit'+str(i)]=configuration(key).copy()
    for i in range(3,9):
        mix=rng.dirichlet([4.,2.,1.]);w=mix@weights;w=np.maximum(0,w+rng.normal(0,.055,9));w=w/w.sum()
        menu['routefit'+str(i)]=dict(type='frontier',weights=np.round(w,5).tolist(),gap=int(rng.choice([0,3,7,13,21])))
    save(HERE/'frontier-evolution.json',dict(n=len(rows),reward='actual SUCCESS from A; rescued - 1.7 lost',scores=raw,elite=elite,seed=791128489));save(HERE/'learned-frontiers.json',menu);print(len(rows),elite,raw,flush=True)

if __name__=='__main__':main()
