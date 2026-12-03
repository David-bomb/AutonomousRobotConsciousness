"""Training-only saturation of unresolved directions after freezing the computational budgets."""
from collections import Counter
import hashlib,time
from common import HERE,read,write,restore,safe_gate,legal
from data import spaced
from search import strict,joint
from features import evidence

def main():
    candidates=[];total=Counter();seen=set()
    for name,geo,_ in read(HERE/'train-order.json'):
        trip=read(HERE/'train'/(name+'.json'));first=trip['first'][0][0] if trip['first'] else 10000000
        states=spaced([s for s in trip['states'] if s['step']<first],42)+spaced([s for s in trip['states'] if s['step']>=first],22)
        for s in states:
            v=restore(s['view']);pair=tuple(s['previous'])
            if not safe_gate(v,5):continue
            total['screened_states']+=1;e=evidence(v,pair);lg,m,g,j,c,old,simple,final=e
            unresolved=[a for a in lg if g[a,0]==2 or j is not None and a in simple and j[a,0]==2]
            if not unresolved:continue
            total['unresolved_states']+=1;total['unresolved_actions']+=len(unresolved)
            key=(geo,v.memory,v.position,v.last_move,pair,v.fuel_distance,v.repair_distance)
            if key in seen:continue
            seen.add(key);salt=hashlib.sha256(f'budget-saturation:{geo}:{s["step"]}'.encode()).hexdigest()
            candidates.append((salt,name,geo,s,unresolved))
    results=[];levels=((350,1000),(1500,4000),(6000,16000));summary=[Counter() for _ in levels];start=time.perf_counter()
    for _,name,geo,z,unknown in sorted(candidates)[:120]:
        v=restore(z['view']);pair=tuple(z['previous']);truth=set(z['truth']);record=[];previous=None
        for i,(gc,jc) in enumerate(levels):
            g=strict(v,pair,gc,8)[0];j=joint(v,pair,jc,2)[0];actions={a for a in legal(v) if g[a,0]!=0 and j[a,0]!=0}
            assert truth<=actions and (previous is None or actions<=previous)
            s=summary[i];row=[]
            for a in unknown:
                val=0 if a not in actions else 1 if j[a,0]==1 else 2
                s[['excluded','certified','unresolved'][val]]+=1;row.append([a,int(g[a,0]),int(j[a,0]),val])
                if a==z['wave9']:s['w9_'+['excluded','certified','unresolved'][val]]+=1
            record.append(row);previous=actions
        results.append(dict(name=name,geometry=geo,step=z['step'],true=sorted(truth),values=record))
    write(HERE/'budget-sensitivity.json',dict(screen=total,unique=len(candidates),tested=len(results),limits=levels,
        results=summary,rows=results,seconds=time.perf_counter()-start,selection='first 120 salted geometry and step hashes among unresolved sampling queries; no validation data'))
    print('saturation',total,len(candidates),summary,flush=True)
if __name__=='__main__':main()
