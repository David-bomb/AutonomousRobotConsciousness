"""Explain the first physical divergence under a common W9 prefix; do not retune."""
from common import HERE,env,step,read,write,sha
from controller import Controller,CONFIG,physical_targets
from collections import Counter,defaultdict
import json

def main():
    panel={};examples={};ctrl=Controller()
    for stage in ("pick","hold-1","hold-2"):
        rows=[json.loads(line) for line in (HERE/(stage+".jsonl")).read_bytes().splitlines()]
        counts=defaultdict(Counter);cases=[]
        for row in rows:
            rec=read(HERE/("trips-"+stage)/(row["name"]+".json"))
            base=rec["routes"][rec["chosen"]["wave9"]];by_step=defaultdict(list)
            for mode,key in rec["chosen"].items():
                z=rec["routes"][key]
                if z["events"]:by_step[z["events"][0]["step"]-1].append((mode,z,z["events"][0]))
            if not by_step:continue
            e=env(row);old=(None,None)
            for t,c in enumerate(base["actions"][:max(by_step)+1]):
                if t in by_step:
                    v=e.view;options=physical_targets(v)
                    families={mode.split("/")[0] for mode,_,_ in by_step[t]};ps=ctrl.forecast(v,old,families)
                    for mode,z,event in by_step[t]:
                        family,gate=mode.split("/");maxslack,scope,*_=CONFIG[gate]
                        relevant=[(s,j) for s,j in options if s<=maxslack and (scope!="fuel" or j==0)]
                        s,j=relevant[0];db=e._lengths["FR"[j]];p=e.position;w9=int(c);chosen=event["chosen"]
                        from common import MOVES
                        def gauge(a):
                            dx,dy=MOVES[a].value;return db[(p[0]+dx,p[1]+dy)]
                        d0=db[p];old_down=gauge(w9)<d0;new_down=gauge(chosen)<d0
                        assert gauge(chosen)==event["observed_next"][j] and event["wave9"]==w9
                        change=("both_down" if old_down and new_down else "old_only" if old_down else "new_only" if new_down else "neither")
                        winner=(z["outcome"]=="SUCCESS")-(base["outcome"]=="SUCCESS");outcome={1:"rescued",0:"tied",-1:"lost"}[winner]
                        count=counts[mode];count["first_divergences"]+=1;count["target_"+"FR"[j]]+=1;count[change]+=1
                        count[outcome]+=1;count[outcome+"_"+change]+=1
                        cases.append(dict(name=row["name"],mode=mode,step=t+1,target="FR"[j],slack=s,stock=[v.fuel,v.health],
                            gauges=[v.fuel_distance,v.repair_distance],previous=old,wave9=w9,selected=chosen,
                            predicted_down=[float(ps[family][0][j,a,2]) for a in (w9,chosen)],
                            measured_next=[gauge(w9),gauge(chosen)],next_direction=change,terminal=outcome,
                            baseline=base["outcome"],candidate=z["outcome"]))
                old=step(e,int(c))
        panel[stage]=counts;examples[stage]=cases
    write(HERE/"gate-cases.json",examples);write(HERE/"gate-diagnostics.json",dict(stages=panel,case_sha=sha(HERE/"gate-cases.json")))
    print("gate diagnostics", {k:v.get("connected/both2") for k,v in panel.items()},flush=True)
if __name__=="__main__":main()
