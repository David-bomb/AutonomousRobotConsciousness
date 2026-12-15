"""Train-only paired physical ablations of the frozen wave1 sensor estimate."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
from itertools import islice
import json
import os
from pathlib import Path
import sys
import time

for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
sys.dont_write_bytecode=True
import numpy as np

HERE=Path(__file__).resolve().parent
DIP=Path("C:/Users/David/University/Diplom")
WAVE=DIP/"results/RL90-2steps/wave1"
BANK=DIP/"results/E-0016/sequence/spatial/large.jsonl"
sys.path[:0]=[str(WAVE),str(DIP)]
import rl90_wave1 as frozen
from maze.environment import Environment,Status
from maze.interface import Move
from maze.grid import destination
from maze.levels import Level
from maze.datasets import geometry
Teacher=import_module("results.RL-2steps.shared.teacher").Teacher
MOVES=tuple(Move)
ARMS=("observed","true-F","true-R","true-FR","teacher-first","teacher-two","teacher-all")
ORDER_ARMS=("oracle-order","true-FR-oracle-order")
SELECTION=json.loads((WAVE/"selection.json").read_bytes())["parameters"]
assert SELECTION==[9,.52,.8,.7,.3,.8]
POLICY=frozen.Controller(SELECTION)


def save(p,obj):
    data=json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()+b"\n"
    if p.is_file():
        assert p.read_bytes()==data,p
    else:
        tmp=p.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)


def load_rows():
    assert sha256(BANK.read_bytes().replace(b"\r\n",b"\n")).hexdigest()=="0bb741c6a1fe660e9c1f63cfd3df2b27fe9c6d73005c37aaeadea4ae05d47ec1"
    with BANK.open("rb") as f:
        rows=[json.loads(line) for line in islice(f,10700,10800)]
    assert len({r["geometry"] for r in rows})==100 and Counter(r["tier"] for r in rows)=={f"H{i}":25 for i in range(1,5)}
    assert all(geometry(tuple(r["grid"]))==r["geometry"] for r in rows)
    return rows


class MemoHead:
    def __init__(self,fn):
        self.estimate=lru_cache(maxsize=4096)(fn)


class MemoDeparture:
    def __init__(self,fn):
        self.score=lru_cache(maxsize=4096)(fn)

    def decide(self,v,pair):
        return self.score(v)


@lru_cache(maxsize=4096)
def ordinary(v,pair):
    # The actual frozen code receives only Observation and the previous factual measurements.
    POLICY.previous=pair
    return POLICY.scores(v)


def true_signs(teacher,env):
    v=env.view
    result=np.zeros((8,2))
    for a,m in enumerate(MOVES):
        q=destination(env.level.grid,env.position,m)
        if q is not None:
            for k in (0,1):
                field=teacher.distances[k]
                result[a,k]=int(field[q]<field[env.position])
    return result


def replace_signs(v,pair,q,channels,truth,head,target=None):
    legal,own,viable,pref,estimate=head.estimate(v,pair)
    d=np.array([v.fuel_distance,v.repair_distance],float)
    stocks=np.array([v.fuel,2*v.health-1],float)
    priority=-(stocks-d)/5+SELECTION[5]*np.clip((stocks[::-1]-2*d-d[::-1])/8,-3,3)
    priority[d==0]=-100
    mix=np.exp(np.clip(priority-priority.max(),-30,0))
    mix/=mix.sum()
    adjusted=estimate.copy()
    if channels:
        adjusted[:,channels]=truth[:,channels]
    preference=np.exp((pref-pref[legal].max()).clip(-20,0))
    def combine(sign):
        scores=SELECTION[2]*(sign@mix)+SELECTION[3]*viable+SELECTION[4]*preference
        scores[own]+=SELECTION[1]
        return np.where(legal,scores,-1.e6)
    # The untouched reconstruction must match every action score of the archived controller exactly.
    assert np.array_equal(q,combine(estimate))
    if target in ("F","R"):
        mix=np.array([float(target=="F"),float(target=="R")])
    return combine(adjusted)


def next_service(teacher,env):
    """Earliest physically viable complete route among parity-aware first-contact legs."""
    options=[]
    for pos,symbol in teacher.sites.items():
        for parity in (0,1):
            d=teacher.legs[pos].get((env.position,parity))
            if d is None or not 0<d<=min(env.fuel,2*env.health-env.steps%2):
                continue
            fuel=100 if symbol=="F" else env.fuel-d
            health=100 if symbol=="R" else env.health-(env.steps%2+d)//2
            rest=teacher.remaining(pos,fuel,health,env.steps+d)
            if env.steps+d+rest<=env.limit:
                options.append((d+rest,d,symbol,pos))
    return min(options)[2] if options else "unreachable"


def drive(row,arm,teacher,lvl,head,late):
    env=Environment(lvl,health_period=2)
    pair=(None,None)
    first={}
    changes=0
    orders=Counter()
    teacher_steps=0
    actions=bytearray()
    while env.status is Status.RUNNING:
        v=env.view
        use_teacher=arm=="teacher-all" or arm=="teacher-first" and not first or arm=="teacher-two" and len(first)<2
        if use_teacher:
            distances=teacher.scores(env)
            a=int(distances.argmin())
            assert distances[a]<10**8,(row["name"],env.steps)
            teacher_steps+=1
        else:
            q=ordinary(v,pair)
            a=int(q.argmax())
            order_arm=arm in ORDER_ARMS
            if (arm.startswith("true-") or order_arm) and late.decide(v,pair) is None:
                channels={"true-F":[0],"true-R":[1],"true-FR":[0,1],"true-FR-oracle-order":[0,1],
                          "oracle-order":[]}[arm]
                target=next_service(teacher,env) if order_arm else None
                if order_arm:
                    orders[target]+=1
                truth=true_signs(teacher,env) if channels else None
                adjusted=replace_signs(v,pair,q,channels,truth,head,target)
                nxt=int(adjusted.argmax())
                changes+=int(nxt!=a)
                a=nxt
        pair=v.fuel_distance,v.repair_distance
        env.step(MOVES[a])
        actions.append(a)
        c=lvl.grid[env.position[1]][env.position[0]]
        if env.moved and c in "FR" and c not in first:
            first[c]=env.steps
    result=dict(outcome=env.status.name,steps=env.steps,first=first,refuels=env.refuels,repairs=env.repairs,
                terminal=[*env.position,env.fuel,env.health],teacher_steps=teacher_steps,changed_sign_decisions=changes,
                actions=actions.hex(),actions_sha256=sha256(actions).hexdigest())
    if arm in ORDER_ARMS:
        result["oracle_selections"]=dict(orders)
    return result


def main():
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--order-only",action="store_true")
    opts=ap.parse_args()
    arms=ORDER_ARMS if opts.order_only else ARMS
    rows=load_rows()
    files=["rl90_wave1.py","selection.json","path-pilot.pt","departure_v2.py","path_model.py","policy.py","survey-v2.dll",
           "survey.dll","paths.dll","paths.bin","train-reserve-weights.json"]
    def hash_file(path):
        with path.open("rb") as f:
            from hashlib import file_digest
            return file_digest(f,"sha256").hexdigest()
    lock=dict(start=10700,stop=10800,arms=arms,health_period=2,baseline_files={f:hash_file(WAVE/f) for f in files},
              bank_sha256_lf="0bb741c6a1fe660e9c1f63cfd3df2b27fe9c6d73005c37aaeadea4ae05d47ec1",
              maps=[dict(id=r["name"],geometry=r["geometry"],tier=r["tier"],fuel=r["fuel"],health=r["health"]) for r in rows])
    save(HERE/("order-lock.json" if opts.order_only else "lock.json"),lock)
    target=HERE/("order-episodes" if opts.order_only else "episodes")
    target.mkdir(exist_ok=True)
    real_head,real_late=frozen.trained()
    head,late=MemoHead(real_head.estimate),MemoDeparture(real_late.decide)
    frozen.trained=lambda:(head,late)
    started=time.monotonic()
    for i,row in enumerate(rows,1):
        dest=target/(row["name"]+".json")
        if dest.is_file():
            continue
        lvl=Level.parse("\n".join([row["name"],f'{row["fuel"]} {row["health"]}',*row["grid"]]))
        teacher=Teacher(lvl)
        results={arm:drive(row,arm,teacher,lvl,head,late) for arm in arms}
        save(dest,dict(id=row["name"],geometry=row["geometry"],tier=row["tier"],arms=results))
        # Avoid carrying episode data into the next geometry.
        ordinary.cache_clear()
        head.estimate.cache_clear()
        late.score.cache_clear()
        if i%5==0 or i==1:
            print(f"{i}/100, {time.monotonic()-started:.1f} s",flush=True)


if __name__=="__main__":
    main()
