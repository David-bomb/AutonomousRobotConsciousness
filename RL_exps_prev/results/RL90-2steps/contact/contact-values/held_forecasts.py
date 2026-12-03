"""Read the real held trajectory without branching; grade predictions only where its future followed W9."""
from collections import Counter
import gzip
import json
import sys
import numpy as np
import torch
import contact_policy as pol
from contact_banks import HERE,rows,put,sha
from contact_data import level
from contact_assess import first
from maze.environment import Environment,Status
TYPES=("F","R","SUCCESS","EMPTY","BROKEN","LIMIT")
def rounded(a):return np.round(np.asarray(a,dtype=np.float64),5).tolist()
def main():
    torch.set_num_threads(1);weights=(HERE/"frozen.pt").read_bytes()
    cases=[];metrics={};overrides=[]
    for split in ("hold-1","hold-2"):
        for row in rows(split):
            arms=json.loads((HERE/split/(row["name"]+".json")).read_bytes())["arms"]
            t=arms["contact"];baseline=arms["wave9"];base_first=first(baseline)
            goal=first(t);expected=goal["kind"] if goal["kind"]!="none" else t["outcome"];actual=TYPES.index(expected)
            last=max((f[0] for f in t["first_changes"]),default=-1)
            ctrl=pol.load(weights);e=Environment(level(row),health_period=2);pair=(None,None);states=[]
            stop=goal["step"];seq=bytes.fromhex(t["actions"])
            for step,a in enumerate(seq[:stop]):
                v=e.view;assert e.status is Status.RUNNING and not(e.refuels or e.repairs)
                out,m,pr,q,near,order=pol.forward(ctrl.models,v,pair);z=out.mean(0)
                scores=np.asarray(ctrl.scores(v));assert scores.argmax()==a
                eligible=pol.ancestor.margin.previous.active(v);conditional=step>=last
                stats=z[a];eta=float(np.expm1(2*np.clip(stats[10],0,3)));pred=int(stats[:6].argmax())
                if t["first_changes"] and step==t["first_changes"][0][0]:
                    old=int(q.argmax());assert old!=a
                    other=bytes.fromhex(baseline["actions"])
                    assert other[:step]==seq[:step] and other[step]==old
                    labels=[]
                    for ac,trip,act,calibrated in ((old,baseline,base_first,True),(a,t,goal,conditional)):
                        vv=z[ac]
                        labels.append(dict(action=ac,predicted=TYPES[int(vv[:6].argmax())],
                            predicted_time=float(np.expm1(2*np.clip(vv[10],0,3))),predicted_nonrenewed_ticks=35*float(vv[11]),
                            viable_probability=float(vv[14]),remaining_actual_time=act["step"]-step,
                            actual_kind=act["kind"] if act["kind"]!="none" else trip["outcome"],actual_first=act,
                            subsequent_actual_actions_follow_W9=bool(calibrated),terminal=trip["outcome"]))
                    overrides.append(dict(split=split,name=row["name"],geometry=row["geometry"],step=step,fuel=v.fuel,health=v.health,
                                          outcome="gain" if baseline["outcome"]!="SUCCESS" and t["outcome"]=="SUCCESS" else
                                          "loss" if baseline["outcome"]=="SUCCESS" and t["outcome"]!="SUCCESS" else "same success class",
                                          baseline=labels[0],contact=labels[1]))
                if conditional:
                    groups=["all_W9_suffixes",split]
                    if eligible:groups.append("eligible_W9_suffixes")
                    if step==max(last,0):groups.append("first_certified_suffix_per_map")
                    if a!=int(q.argmax()):groups.append("last_actual_override")
                    for group in groups:
                        s=metrics.setdefault(group,Counter());s["n"]+=1;s["correct_kind"]+=int(actual==pred)
                        s["absolute_time_error"]+=abs(eta-(stop-step));s["squared_type_brier"]+=float(((stats[:6]-np.eye(6)[actual])**2).sum())
                        if expected in ("F","R"):
                            factor=2 if expected=="F" else 1;s["contacts"]+=1
                            s["absolute_nonrenewed_error_ticks"]+=abs(35*float(stats[11])-factor*goal["stock"])
                states.append(dict(step=step,position=list(v.position),stock=[v.fuel,v.health],sensors=[v.fuel_distance,v.repair_distance],
                  previous=list(pair),legal=m.astype(int).tolist(),admissible=pr.astype(int).tolist(),action=a,W9_action=int(q.argmax()),
                  decision_active=bool(eligible),subsequent_real_actions_follow_W9=bool(conditional),
                  W9_scores=rounded(q),contact_scores=rounded(scores),first_type_probabilities=rounded(z[:,:6]),
                  predicted_time=rounded(np.expm1(2*np.clip(z[:,10],0,3))),predicted_nonrenewed_ticks=rounded(35*z[:,11]),
                  predicted_viability=rounded(z[:,14]),predicted_utility=rounded(z[:,26]),predicted_sparse_terminal_success=rounded(z[:,18])))
                pair=(v.fuel_distance,v.repair_distance);e.step(pol.MOVES[a])
            assert e.steps==stop and (e.refuels or e.repairs or e.status is not Status.RUNNING)
            cases.append(dict(split=split,name=row["name"],geometry=row["geometry"],observed_first=goal,
                              measured_kind=expected,last_changed_step=last,states=states))
            for g in (pol.public,pol.ancestor.features,pol.ancestor.reference,pol.ancestor.margin.observation):g.cache_clear()
    f=HERE/"held-public-forecasts.json.gz"
    if not f.exists():
        with f.open("wb") as stream,gzip.GzipFile(fileobj=stream,mode="wb",mtime=0) as z:
            z.write(json.dumps(cases,separators=(",",":")).encode())
    for s in metrics.values():
        s["kind_accuracy"]=s["correct_kind"]/s["n"];s["time_mae"]=s["absolute_time_error"]/s["n"]
        s["multiclass_brier"]=s["squared_type_brier"]/s["n"]
        if s["contacts"]:s["nonrenewed_mae_ticks"]=s["absolute_nonrenewed_error_ticks"]/s["contacts"]
    put(HERE/"held-conditional-accuracy.json",dict(n=len(cases),metrics=metrics,archive=sha(f),
        scope="All actual candidate steps to first contact are logged. Forecast grading requires that every action strictly after the examined move through that contact agreed with stock W9. No held action was forced."))
    put(HERE/"held-first-overrides.json",dict(n=len(overrides),counts=Counter(r["outcome"] for r in overrides),
        both_real_arms_follow_W9_after_choice=sum(r["contact"]["subsequent_actual_actions_follow_W9"] for r in overrides),rows=overrides))
    print("held public forecasts",len(cases),sum(len(c["states"]) for c in cases),flush=True)
if __name__=="__main__":main()
