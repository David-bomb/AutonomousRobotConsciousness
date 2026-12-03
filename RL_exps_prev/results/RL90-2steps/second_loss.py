"""Locate and replay the second irreversible move on physically rescued early training branches."""
from collections import Counter
import json
import sys
from zipfile import ZipFile
import torch
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
from audit_fuel_gradient import Board,Trip
from audit_station_capacity import native
from pack_selection_runs import archive
sys.path.insert(0,str(SURVEY))
from late_opportunities import env_for,first_loss,prefix,teacher,clone
from late_sequences import branch


def main():
    torch.set_num_threads(1);lines=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    original=HERE/"capacity-causal-training-trips.zip";src=ZipFile(original)
    folder=SURVEY/"second-loss";folder.mkdir(exist_ok=True)
    facts=Counter();by_stage={};out=[];files=[];actions=0
    for name in src.namelist():
        data=json.loads(src.read(name));i=data["index"]
        selected=[b for b in data["branches"] if b["truth"]==[False,True]]
        if not selected:continue
        row=json.loads(lines[i]);board=Board(row)
        prior=bytes.fromhex(json.loads((SURVEY/"router-trips"/(row["name"]+".0.json")).read_bytes())["actions"])
        for b in selected:
            facts["restored"]+=1
            facts["already_won"]+=b["outcome"]=="SUCCESS"
            if b["outcome"]=="SUCCESS":continue
            path=folder/f"{i:05}-{b['step']}.json";files.append(path)
            full=prior[:b["step"]]+bytes.fromhex(b["actions"])
            if not path.exists():
                initial=env_for(row);t=first_loss(initial,full);assert t is not None and t>b["step"]
                env,pair=prefix(initial,full,t);oracle=teacher.Teacher(env.level)
                q=oracle.scores(env);assert q[full[t]]>=teacher.INF and min(q)<teacher.INF
                v=env.view;p=v.position[1]*board.width+v.position[0]
                unlimited=native(board,[(p,v.fuel,v.health,t%2)],100)[0,1,1:]
                stage=("F" if env.refuels else "")+("R" if env.repairs else "")
                arms={}
                for n in (1,4,"station"):
                    r=branch(clone(env),pair,oracle,n)
                    arms[str(n)]=dict(outcome=r["outcome"],teacher_steps=r["teacher_steps"],actions=full[:t].hex()+r["actions"])
                result=dict(index=i,first=b["step"],second=t,first_action=b["action"],second_action=full[t],stage=stage or "before",
                            before_fuel=v.fuel,before_health=v.health,refuels=env.refuels,repairs=env.repairs,
                            permitted_unlimited=[j for j in range(8) if unlimited[j]],base=b["outcome"],baseline=full.hex(),arms=arms)
                put(path,encode(result))
            result=json.loads(path.read_bytes());summary=by_stage.setdefault(result["stage"],Counter())
            summary["cases"]+=1;summary["rescued_move_still_impossible_unlimited"]+=result["second_action"] not in result["permitted_unlimited"]
            logs={full.hex():[("base",b["outcome"])]}
            for key,arm in result["arms"].items():
                logs.setdefault(arm["actions"],[]).append((key,arm["outcome"]))
            for log,targets in logs.items():
                trip=Trip(board)
                for a in bytes.fromhex(log):trip.step(a)
                actions+=trip.n
                for key,outcome in targets:
                    assert trip.status==outcome
                    summary[key]+=trip.status=="SUCCESS"
            out.append({k:v for k,v in result.items() if k not in ("arms","baseline")})
            print(i,b["step"],result["second"],result["stage"],[a["outcome"] for a in result["arms"].values()],flush=True)
    assert facts["restored"]==64 and facts["already_won"]==41 and len(files)==23
    archive("second-loss-trips",files)
    put(SURVEY/"second-loss-audit.json",encode(dict(parent=dict(facts),by_stage=by_stage,cases=out,
        unique_replayed_actions=actions,plan=digest(HERE/"second-loss-plan.json"),source=digest(original),
        archive=digest(HERE/"second-loss-trips.zip"))))
    print(by_stage,actions,flush=True)


if __name__=="__main__":main()
