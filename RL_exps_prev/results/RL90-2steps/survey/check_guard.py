"""Compare the relaxation with full-map viability at the same physical training states."""
from hashlib import sha256
from importlib import import_module
import json
import numpy as np
from guard_policy import counts
from policy import HERE,ROOT,MOVES,prior
from maze.levels import Level
from maze.environment import Environment,Status
tutor=import_module("results.RL-2steps.shared.teacher")

def main():
    rows={r["name"]:r for r in map(json.loads,(ROOT/"results/E-0016/sequence/train.jsonl").read_bytes().splitlines())}
    targets=sorted((HERE.parent/"sensor/samples2").glob("*.npz"))
    n=legal=viable=removed=spared=0;logs=[]
    for file in targets:
        if file.stem not in rows:continue
        r=rows[file.stem];lvl=Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]]))
        t=tutor.Teacher(lvl);env=Environment(lvl,health_period=2);prev=(None,None)
        with np.load(file) as z:actions=z["actions"]
        for act in [*actions,-1]:
            if env.status!=Status.RUNNING:break
            view=env.view
            if min(view.fuel-view.fuel_distance,2*view.health-view.repair_distance)<=18 and len(t.edges[env.position])>1:
                values=counts(view,prev);possible=values[:,1]>0
                truth=t.scores(env)<tutor.INF
                if (truth&~possible).any():
                    raise ValueError((r["name"],env.steps,values,truth))
                mask=np.array([tutor.destination(lvl.grid,view.position,m) is not None for m in MOVES])
                n+=1;legal+=int(mask.sum());viable+=int(truth.sum())
                removed+=int((mask&~possible).sum())
                spared+=int(possible.sum())
            if act<0:break
            prev=view.fuel_distance,view.repair_distance;env.step(MOVES[act])
        logs.append(file.stem)
        if len(logs)%100==0:print(len(logs),n,removed,flush=True)
    out=dict(maps=len(logs),states=n,legal_actions=legal,actual_viable=viable,excluded=removed,
             retained=spared,incorrectly_excluded=0,hash=sha256((HERE/"metric_guard.dll").read_bytes()).hexdigest())
    (HERE/"guard-check.json").write_text(json.dumps(out,indent=2),encoding="utf8");print(out)
if __name__=="__main__":main()
