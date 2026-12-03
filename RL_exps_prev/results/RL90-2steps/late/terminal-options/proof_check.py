"""Compare proof masks with privileged true-map action feasibility on genuine train snapshots."""
import json
from collections import Counter
from banks import HERE,save
from common import prefix,advance
from collect import Teacher
from trials import records,maps
from certified import bounds
from visible_rollout import next_view

def main():
    data=[];counts=Counter();next_errors=[]
    for split in ('original','fit'):
        successes=0
        for row in records(split):
            if row['successful']:
                successes+=1
                if successes>60:continue
            full=bytes.fromhex(row['base']['actions']);snap=[(s['step'],'late_failure') for s in row['difficult']] or [(s['step'],'success') for s in row['successful'][:1]]
            r=maps(split)[row['index']]
            for step,k in snap:
                e,h=prefix(r,full[:step]);v=e.view;b=full[step];z=bounds(v,h);tt=Teacher(e.level);actual=tt.scores(e)<10**8
                wrong=[i for i in range(8) if actual[i] and z[i,0] and not z[i,1]];last=bool(row['late_failure'] and step==row['late_failure']['step'])
                nv,_=next_view(v,h,b,int((e.steps+1)%2==0));nh=advance(e,b)
                if nv is not None:
                    counts['known_next_view']+=1
                    if nv!=e.view:
                        counts['incorrect_next_view']+=1;next_errors.append(dict(geometry=row['geometry'],step=step,fields=[k for k in nv.__dataclass_fields__ if getattr(nv,k)!=getattr(e.view,k)]))
                valid=not wrong;counts['states']+=1;counts['false_proofs']+=len(wrong);counts['true_doomed_baseline']+=int(not actual[b]);counts['proved_doomed_baseline']+=int(not z[b,1]);counts['last']+=int(last);counts['proved_last']+=int(last and not z[b,1]);
                if last or wrong:data.append(dict(geometry=r['geometry'],split=split,step=step,current=b,group=k,true=actual.astype(int).tolist(),possible=z[:,1].tolist(),false_proofs=wrong))
    save(HERE/'proof-check.json',dict(counts=counts,cases=data,next_errors=next_errors));print(dict(counts),flush=True)
if __name__=='__main__':main()
