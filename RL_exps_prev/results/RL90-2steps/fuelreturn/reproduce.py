"""Reload the frozen controller and compare each normal-entry-point action with its receipt."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from runtime import HERE,MOVES,Status,bank,env_for,save
from fuel_policy import load
from analysis_support import checksum
from functools import lru_cache

@lru_cache(1)
def frozen():return load()
def check(job):
    row,reference,one_argument=job;env=env_for(row);previous=(None,None);total=0
    if one_argument:
        from step_controller import load as adapter
        controller=adapter()
    while env.status is Status.RUNNING:
        v=env.view;q=controller.scores(v) if one_argument else frozen().scores(v,previous)
        choice=int(q.argmax())
        if choice!=int(reference['actions'][total]):raise ValueError((row['name'],total,choice,reference['actions'][total]))
        previous=v.fuel_distance,v.repair_distance;env.step(MOVES[choice]);total+=1
    assert (env.status.name,total,env.refuels,env.repairs)==tuple(reference[k] for k in ('outcome','steps','refuels','repairs'))
    return total
def main():
    ap=argparse.ArgumentParser();ap.add_argument('split',choices=['A','B','dev']);ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--output',type=Path);ap.add_argument('--limit',type=int);ap.add_argument('--single',action='store_true')
    a=ap.parse_args();assert 1<=a.workers<=2
    source=HERE/('reported-'+a.split+'.jsonl');rows={r['geometry']:r for r in bank(a.split)}
    tasks=[(rows[z['geometry']],z['results'][3],a.single) for z in map(json.loads,source.read_bytes().splitlines())]
    if a.limit:tasks=tasks[:a.limit]
    with ProcessPoolExecutor(a.workers) as pool:steps=list(pool.map(check,tasks))
    record=dict(split=a.split,success=True,maps=len(steps),actions=sum(steps),ledger=checksum(source),
        policy_directory=str(HERE),interface='step_controller.load().scores(view).argmax()' if a.single else 'fuel_policy.load().scores(view,previous).argmax()')
    if a.output:save(a.output,record)
    print(record)
if __name__=='__main__':main()
