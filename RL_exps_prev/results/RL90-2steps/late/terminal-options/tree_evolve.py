"""Fit a second option population to paired physical outcomes on distinct late geometries."""
from collections import defaultdict
import json
from banks import HERE,save
from common import np
from front import FRONT

def main():
    rows=list(map(json.loads,(HERE/'advanced.jsonl').read_bytes().splitlines()));result={};seeds={}
    for name in [k for k in rows[0]['runs'] if k.startswith('tree-')]:
        groups=defaultdict(list)
        for r in rows:
            base=r['runs']['parent']['outcome']=='SUCCESS';candidate=r['runs'][name]['outcome']=='SUCCESS'
            groups[r['geometry']].append((int(candidate and not base),int(base and not candidate)))
        win=sum(sum(z[0] for z in rr)/len(rr) for rr in groups.values());loss=sum(sum(z[1] for z in rr)/len(rr) for rr in groups.values())
        result[name]=dict(wins=win,loss=loss,objective=win-1.7*loss)
    elite=sorted(result,key=lambda k:result[k]['objective'],reverse=True)[:2];rng=np.random.default_rng(791128455);top=FRONT[elite[0]]
    seeds['branch0']=top.copy()
    for i in range(1,10):
        alpha=rng.beta(1,4);base={k:(1-alpha)*top[k]+alpha*FRONT[elite[1]][k] for k in top}
        conf={k:bool(round(base[k])) for k in ('safe','only','renew')};conf['only']=i not in (4,8);conf['renew']=False
        conf['margin']=int(rng.choice([0,2,4,9])) if not conf['only'] else 0
        for k,scale,lo,hi in [('goal',.32,0.,1.5),('joint',.19,0.,1.2),('direct',.08,.1,1.),('cut',.10,.08,.75)]:
            conf[k]=round(float(np.clip(base[k]+rng.normal(0,scale),lo,hi)),4)
        seeds['branch'+str(i)]=conf
    save(HERE/'learned-tree.json',seeds);save(HERE/'tree-evolution.json',dict(objectives=result,elite=elite,geometries=len(groups),n=len(rows),seed=791128455));print(elite,result,flush=True)

if __name__=='__main__':main()
