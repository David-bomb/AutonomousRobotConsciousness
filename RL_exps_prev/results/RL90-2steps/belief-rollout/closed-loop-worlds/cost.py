"""Paired forward cost on registered train-only pilot inputs with the same public proposal."""
import time
import numpy as np
import analysis as A
from core import HERE,decide,save,unpack
from ordinary import proposal,value
def main():
    cases={c['id']:c for c in A.read('public.json')};ids=A.read('pilot-ids.json');warm=next(c for c in cases.values() if c['split']=='train' and c['id'] not in ids)
    v,h=unpack(warm['obs']);value(v,h,24);rows=[]
    for key in ids:
        c=cases[key];v,h=unpack(c['obs']);t0=time.perf_counter();z=proposal(v,h);t1=time.perf_counter()
        assert z is not None and z[:2]==(c['own'],c['alternative'])
        value(v,h,1);t2=time.perf_counter();value(v,h,24);t3=time.perf_counter()
        rows.append(dict(id=key,common=t1-t0,immediate=t2-t1,closed_loop=t3-t2))
    stats={}
    for k in ('common','immediate','closed_loop'):
        a=np.array([r[k]+(0 if k=='common' else r['common']) for r in rows]);stats[k]=dict(mean=float(a.mean()),median=float(np.median(a)),p90=float(np.quantile(a,.9)))
    save(HERE/'runtime-cost.json',dict(rows=rows,seconds_including_common=stats));print(stats,flush=True)
if __name__=='__main__':main()
