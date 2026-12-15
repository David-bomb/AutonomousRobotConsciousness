"""Training-only physical continuation at real last-viable mistakes and matched successes."""
import argparse,json
import numpy as np
from banks import HERE,SOURCE,lines,save
from data import logs,validate_index
from physical import env,MOVES
from paired_routes import episode
from fuel_policy_local import make

def register():
    meta=[];idx=[];tier=[];fam=[]
    for f in sorted((HERE/'data').glob('logged-*.npz')):
        with np.load(f) as z:
            meta.append(z['meta']);idx.append(z['idx']);tier.append(z['tier']);fam.append(z['fam'])
    m=np.concatenate(meta).astype(int);i=np.concatenate(idx);fam=np.concatenate(fam);tier=np.concatenate(tier);failed=np.flatnonzero((m[:,13]==1)&(m[:,14]==2));pos=np.flatnonzero(m[:,14]==1);records=[];used=set()
    # Same severity, phase and F slack take precedence over path length in matching.
    for j in sorted(failed,key=lambda j:(-int(tier[j]),abs(int(m[j,2]-m[j,4])),int(i[j]))):
        q=np.array([k for k in pos if int(i[k]) not in used]);jgap=m[j,2]-m[j,4];pgap=m[q,2]-m[q,4]
        cost=150*(tier[q]!=tier[j])+35*((m[q,10]>0)!=(m[j,10]>0))+35*((m[q,11]>0)!=(m[j,11]>0))+20*(fam[q]!=fam[j])+np.minimum(80,np.abs(pgap-jgap))*2+np.abs(m[q,4]-m[j,4])*.50+np.abs(m[q,3]-m[j,3])*.25+np.abs(m[q,0]-m[j,0])*.03
        k=q[cost.argmin()];used.add(int(i[k]));records.append([dict(index=int(i[t]),step=int(m[t,0]),tier=int(tier[t]),fam=int(fam[t]),meta=m[t].tolist(),held_from_head_fit=validate_index(int(i[t]))) for t in (j,k)])
    save(HERE/'critical-cohort.json',records);print('paired',len(records),flush=True);return records
def main():
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--start',type=int,default=0);p.add_argument('--every',type=int,default=1);a=p.parse_args();cohort=register() if a.register or not (HERE/'critical-cohort.json').exists() else json.loads((HERE/'critical-cohort.json').read_bytes())
    if a.register:return
    cfg=json.loads((HERE/'freeze.json').read_bytes());rows=lines(SOURCE);source=logs();out=HERE/'critical-physical';out.mkdir(exist_ok=True);options={'parent':None,**{arm:make(arm,cfg['preset']) for arm in ('family','ordinary')}}
    for k in range(a.start,len(cohort),a.every):
        path=out/f'{k:03}.json';
        if path.exists():continue
        pack=[]
        for d in cohort[k]:
            i=d['index'];s=d['step'];r=rows[i];prefix=bytes.fromhex(source[i]['base']['actions']);e=env(r);h=(None,None)
            for b in prefix[:s]:h=(e.view.fuel_distance,e.view.repair_distance);e.step(MOVES[b])
            routes=episode(r,options,e,h);assert routes['parent']['actions']==prefix[s:].hex() and routes['parent']['outcome']==source[i]['base']['outcome'];pack.append(dict(index=i,geometry=r['geometry'],step=s,routes=routes))
        path.write_text(json.dumps(pack,separators=(',',':')))
        if k%20 in (0,1):print('critical',k,flush=True)
if __name__=='__main__':main()
