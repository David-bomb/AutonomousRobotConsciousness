"""Replay one emitted scorer plus original conservative early policy from each actual start."""
import argparse,json,sys,os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
from pathlib import Path
for envname in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[envname]="1"
from baseline import HERE,MODEL,MOVES,Status,environment,rows

@lru_cache(maxsize=1)
def backup():
    import torch
    torch.set_num_threads(1)
    return import_module("results.E-0016.prev-two.cautious_policy").load(MODEL.read_bytes())

def check(job):
    row,record,module,weights=job
    policy=import_module(module).load(HERE/weights);early=backup();early.reset()
    sim=environment(row);past=(None,None);trace=[]
    while sim.status is Status.RUNNING:
        v=sim.view;q=policy.decide(v,past)
        if q is None:
            early.previous=past;act=MOVES.index(early.choose(v))
        else:act=int(q.argmax())
        past=v.fuel_distance,v.repair_distance
        trace.append(act);sim.step(MOVES[act])
    assert "".join(map(str,trace))==record['actions'],row['name']
    assert sim.status.name==record['outcome'] and sim.steps==record['steps']
    assert (sim.refuels,sim.repairs)==(record['refuels'],record['repairs'])
    assert list(sim.position)==record['xy'] and [sim.fuel,sim.health]==record['stocks']
    return dict(name=row['name'],geometry=row['geometry'],actions_sha256=sha256(bytes(trace)).hexdigest(),
                outcome=sim.status.name,steps=sim.steps)

def main():
    p=argparse.ArgumentParser();p.add_argument('bank',choices=['train','dev']);p.add_argument('ledger');p.add_argument('index',type=int)
    p.add_argument('module');p.add_argument('weights');p.add_argument('--workers',default=1,type=int);a=p.parse_args()
    bank={r['name']:r for r in rows(a.bank)};jobs=[]
    for line in (HERE/(a.ledger+'.jsonl')).read_bytes().splitlines():
        rec=json.loads(line);r=next(x for x in rec['results'] if x['index']==a.index)
        jobs.append((bank[rec['name']],r,a.module,a.weights))
    with ProcessPoolExecutor(a.workers) as pool:receipts=list(pool.map(check,jobs))
    pack=dict(ledger=a.ledger,index=a.index,scorer=a.module,weights_sha256=sha256((HERE/a.weights).read_bytes()).hexdigest(),
              baseline_sha256=sha256(MODEL.read_bytes()).hexdigest(),maps=len(receipts),
              successes=sum(r['outcome']=='SUCCESS' for r in receipts),receipts=receipts)
    (HERE/(a.ledger+'-frozen-replay.json')).write_text(json.dumps(pack),encoding='utf8')
    print(pack['maps'],pack['successes'])
if __name__=='__main__':main()
