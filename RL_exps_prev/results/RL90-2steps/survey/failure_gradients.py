"""Explain the last physically recoverable decision on each failed training ride."""
from collections import Counter
import json
import numpy as np
from late_opportunities import teacher,env_for,prefix,HERE
from clone_wave4 import SOURCE
from maze.grid import wave


def main():
    raw=SOURCE.read_bytes().splitlines()
    records=[];cohorts={}
    for i in range(600):
        row=json.loads(raw[i])
        sample=json.loads((HERE/"late-opportunity-data"/f"{i:05}.json").read_bytes())
        t=sample["first_irreversible"]
        if t is None:continue
        moves=bytes.fromhex(sample["base"]["actions"]);env,_=prefix(env_for(row),moves,t)
        oracle=teacher.Teacher(env.level);cost=oracle.scores(env)
        safe=cost<teacher.INF;own=moves[t]
        assert safe.any() and not safe[own]
        signs=oracle.gradients(env)
        good=[set(np.flatnonzero(signs[:,k]==0).tolist()) for k in (0,1)]
        viable=set(np.flatnonzero(safe).tolist())
        dg=next(d for p,d,_ in wave(env.level.grid,[env.position]) if p==env.level.goal)
        phase="both" if env.refuels and env.repairs else "F" if env.refuels else "R" if env.repairs else "before"
        ref=int(env.steps%2)
        fs=env.fuel-env.view.fuel_distance;hs=2*env.health-ref-env.view.repair_distance
        rec=dict(index=i,geometry=row["geometry"],tier=row["tier"],kind=row["family"],step=t,
                 phase=phase,stock=[env.fuel,env.health],gauge=[env.view.fuel_distance,env.view.repair_distance],
                 distance_B=dg,slack=[fs,hs],own=own,viable=sorted(viable),
                 fuel_down=sorted(good[0]),repair_down=sorted(good[1]))
        records.append(rec)
        for k in ("all",row["tier"],phase,row["tier"]+"-"+phase):
            acc=cohorts.setdefault(k,Counter());acc["n"]+=1
            for s,down,slack,budget in (("F",good[0],fs,env.fuel),("R",good[1],hs,2*env.health-ref)):
                acc[s+"_only_direction"]+=viable<=down
                acc[s+"_down_always_safe"]+=bool(down) and down<=viable
                acc[s+"_exact"]+=down==viable
                acc[s+"_own_increases_or_holds"]+=own not in down
                acc[s+"_tight_and_goal_far"]+=slack<=1 and dg>budget
            acc["one_viable_action"]+=len(viable)==1
            acc["at_opening"]+=int(t==0)
    output=dict(cohorts=cohorts,maps=records,meaning="all last physically viable states on the first 600 real wave9 training trips; gradients are privileged training labels")
    (HERE/"failure-gradients.json").write_text(json.dumps(output,indent=2),encoding="utf8")
    for kind in ("all","H4","before","R","both"):print(kind,cohorts.get(kind),flush=True)


if __name__=="__main__":main()
