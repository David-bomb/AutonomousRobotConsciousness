"""Replay original starts under each trained option; keep all terminal ledgers."""
import argparse,json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import numpy as np
from runtime import HERE,MOVES,Status,env_for,bank,scores,save

def drive(job):
    row,version,opts,ids=job
    if version!='control':
        from fuel_policy import adjust,raw
        get=lru_cache(16000)(raw)
    sim=env_for(row);ref=lru_cache(16000)(scores);results=[]
    for idx in ids:
        sim.reset();pair=(None,None);trace=[];first_f=first_r=gate=intervene=None;before=changes=0
        while sim.status is Status.RUNNING:
            v=sim.view;q,late=ref(v,pair)
            a0=int(q.argmax())
            if late and gate is None:gate=sim.steps
            if version=='control':a=a0
            else:a=int(adjust(v,pair,q,late,opts[idx],get).argmax())
            if a!=a0:
                changes+=1
                if first_f is None and first_r is None:before+=1
                if intervene is None:intervene=sim.steps
            trace.append(a);pair=v.fuel_distance,v.repair_distance;sim.step(MOVES[a])
            if first_f is None and sim.refuels:first_f=sim.steps
            if first_r is None and sim.repairs:first_r=sim.steps
        results.append(dict(index=idx,outcome=sim.status.name,steps=sim.steps,first_f=first_f,first_r=first_r,
           activated=gate,first_change=intervene,changes=changes,changes_before_contact=before,
           refuels=sim.refuels,repairs=sim.repairs,xy=sim.position,stocks=[sim.fuel,sim.health],actions=''.join(map(str,trace))))
    return dict(name=row['name'],geometry=row['geometry'],results=results)

def metrics(results):
    success=lambda s:s['outcome']=='SUCCESS'
    any_contact=lambda s:s['first_f'] is not None or s['first_r'] is not None
    both=lambda s:s['first_f'] is not None and s['first_r'] is not None
    return dict(n=len(results),success=sum(map(success,results)),contact=sum(map(any_contact,results)),
        contact_success=sum(any_contact(s) and success(s) for s in results),both=sum(map(both,results)),
        both_success=sum(both(s) and success(s) for s in results),late=sum(s['activated'] is not None for s in results),
        late_success=sum(s['activated'] is not None and success(s) for s in results),
        changed=sum(bool(s['changes']) for s in results),changed_before_contact=sum(bool(s['changes_before_contact']) for s in results),
        steps=sum(s['steps'] for s in results),outcomes=dict(Counter(s['outcome'] for s in results)))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('version');ap.add_argument('split',choices=['fit','pick','A','B','dev'])
    ap.add_argument('--count',type=int);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--ids')
    ap.add_argument('--from-weights');ap.add_argument('--configs');ap.add_argument('--label');ap.add_argument('--unshared',action='store_true');a=ap.parse_args()
    assert 1<=a.workers<=2
    rows=bank(a.split);rows=rows[:a.count] if a.count else rows
    if a.version=='control':opts=[None]
    elif a.configs:opts=json.loads((HERE/a.configs).read_bytes())['candidates']
    elif a.from_weights:opts=[json.loads((HERE/a.from_weights).read_bytes())['weights']]
    else:
        from fuel_policy import options
        opts=options(a.version)
    ids=list(map(int,a.ids.split(','))) if a.ids else list(range(len(opts)))
    name=(a.label or a.version)+'-'+a.split;dest=HERE/(name+'.jsonl')
    old=[json.loads(s) for s in dest.read_bytes().splitlines()] if dest.exists() else []
    done={r['geometry'] for r in old}
    run=drive
    jobs=[(r,a.version,opts,ids) for r in rows if r['geometry'] not in done]
    if a.version!='control' and not a.unshared:
        from branching import drive_reference
        run=drive_reference;original=HERE/('control-'+a.split+'.jsonl')
        ref={z['geometry']:z['results'][0] for z in map(json.loads,original.read_bytes().splitlines())} if original.exists() else {}
        jobs=[(r,opts,ids,ref.get(r['geometry'])) for r in rows if r['geometry'] not in done]
    with ProcessPoolExecutor(a.workers) as pool,dest.open('a',encoding='utf8') as stream:
        for rec in pool.map(run,jobs):
            old.append(rec);stream.write(json.dumps(rec,separators=(',',':'))+'\n');stream.flush()
            if len(old)%25==0:print(name,len(old),flush=True)
    assert len(old)==len(rows)
    m={j:metrics([rec['results'][k] for rec in old]) for k,j in enumerate(ids)}
    record=dict(name=name,bank=a.split,rows=len(rows),candidates=opts,metrics=m,sha256=sha256(dest.read_bytes()).hexdigest())
    if a.split in ('fit','pick') and a.version!='control':
        j=max(ids,key=lambda i:(m[i]['success'],-m[i]['steps'],-i));record['chosen']=j
        save(HERE/(name+'-weights.json'),dict(weights=opts[j],selected=j,source=name))
    save(HERE/(name+'-summary.json'),record)
    print({k:(v['success'],v['contact'],v['late']) for k,v in m.items()})
if __name__=='__main__':main()
