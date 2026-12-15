"""Frozen diagnostics of concrete-site estimates along the held physical candidate trajectories."""
from collections import Counter
import json
import zipfile
import numpy as np
import arrival_policy as pol
from banks import HERE,rows,put,sha
from collect import level,prepare,targets
from maze.environment import Environment,Status
import torch


def stat():
    return dict(tp=0,tn=0,fp=0,fn=0,squared_error=0.)


def update(a,truth,probs):
    t=truth.astype(bool);p=probs>=.5
    a["tp"]+=int((p&t).sum());a["tn"]+=int((~p&~t).sum())
    a["fp"]+=int((p&~t).sum());a["fn"]+=int((~p&t).sum())
    a["squared_error"]+=float(np.square(probs-t.astype(float)).sum())


def main():
    ctrl=pol.load((HERE/"frozen.pt").read_bytes())
    winner=json.loads((HERE/"freeze.json").read_bytes())["winner"]
    results={}
    archive=zipfile.ZipFile(HERE/"physical-episodes.zip")
    for split in ("hold-1","hold-2"):
        counters={k:stat() for k in ("feasible","pre2","pre4","post2","post4","direction")}
        concrete=Counter();errors=Counter();difficult=Counter();proof=Counter();total=0
        failures=[];seen=set();cap=Counter()
        for row in rows(split):
            r=json.loads(archive.read(split+"/"+row["name"]+".json"))["arms"][winner]
            e=Environment(level(row),health_period=2);prepare(e.level);pair=(None,None)
            for a in bytes.fromhex(r["actions"]):
                v=e.view
                if e.refuels or e.repairs:break
                if not pol.previous.active(v):
                    pair=(v.fuel_distance,v.repair_distance);e.step(pol.MOVES[a])
                    continue
                y=targets(e)
                z,mask,_,_=pol.predictions(ctrl.net,v,pair)
                pre=y[:,:,1];post=y[:,:,2]
                x,_=pol.observation(v,pair)
                nearest=np.array([v.fuel_distance]*2+[v.repair_distance]*2+[0])
                bound=np.maximum(1+np.rint(35*x[:,:,19]-x[:,:,20]),nearest)
                relaxation=(bound<=v.fuel)&(bound<=2*v.health)
                tail=np.rint(35*x[:,:,34])
                relaxation[:,:2]&=bound[:,:2]+tail[:,:2]<=2*v.health
                relaxation[:,2:4]&=bound[:,2:4]+tail[:,2:4]<=v.fuel
                hit=x[:,:,53]>.5;relaxation&=~hit.any(1,keepdims=True)|hit
                relaxation&=(pol.previous.admissible(v,pair)[:,1]>0)[:,None]
                proof["checked_site_actions"]+=int(mask.sum())*5
                proof["excluded"]+=int((~relaxation&mask[:,None]).sum())
                proof["true_viable_exclusions"]+=int(((pre>=0)&~relaxation&mask[:,None]).sum())
                progress=(y[:,:,0]<9999)&(y[:,:,0]==y[:,:,0].min(0,keepdims=True))
                for tag,t,prob in (("feasible",pre>=0,z[:,:,0]),("pre2",pre>=1,z[:,:,1]),
                        ("pre4",pre>=2,z[:,:,2]),("post2",post[:,:4]>=1,z[:,:4,3]),("post4",post[:,:4]>=2,z[:,:4,4]),
                        ("direction",progress,z[:,:,7])):
                    update(counters[tag],t[mask],prob[mask])
                viable=(pre[:,:4]>=0).any(0)
                signal=z[mask,:4,0].max(0);single=int(viable.sum())
                if single:
                    concrete["any_F_or_R_attainable"]+=1
                    concrete["top_site_attainable"]+=int(viable[signal.argmax()])
                if single==1:
                    concrete["one_feasible_site"]+=1
                    concrete["exact_on_single"]+=int(viable[signal.argmax()])
                    if not viable[signal.argmax()] and row["name"] not in seen and cap[row["tier"]]<3:
                        seen.add(row["name"]);cap[row["tier"]]+=1
                        failures.append(dict(name=row["name"],tier=row["tier"],step=e.steps,position=list(e.position),
                            fuel=v.fuel,health=v.health,readings=[v.fuel_distance,v.repair_distance],previous=pair,
                            real_station=["F0","F1","R0","R1"][int(viable.argmax())],
                            predicted_station=["F0","F1","R0","R1"][int(signal.argmax())],
                            predictions=signal.tolist(),B_also_viable=bool((pre[:,4]>=0).any())))
                viable_action=(pre>=0).any(1)
                if viable_action[mask].any() and not viable_action[mask].all():
                    difficult["states"]+=1
                    difficult["candidate_action_feasible"]+=int(viable_action[a])
                    old=int(pol.reference(v,pair).argmax())
                    difficult["fuel_strict_action_feasible"]+=int(viable_action[old])
                for k,j in (("pre",1),("post",2)):
                    imax=4 if k=="post" else 5
                    target=y[mask,:imax,j];valid=target>=0
                    zz=z[mask,:imax,5 if k=="pre" else 6]
                    errors[k+"_count"]+=int(valid.sum())
                    errors[k+"_absolute_clipped_steps"]+=float((abs(24*zz-np.minimum(24,2*target))*valid).sum())
                total+=1;pair=(v.fuel_distance,v.repair_distance);e.step(pol.MOVES[a])
        for value in counters.values():
            n=sum(value[k] for k in ("tp","tn","fp","fn"))
            value["brier"]=value["squared_error"]/n
            value["sensitivity"]=value["tp"]/max(1,value["tp"]+value["fn"])
            value["specificity"]=value["tn"]/max(1,value["tn"]+value["fp"])
        results[split]=dict(active_states=total,thresholds=counters,specific_site=concrete,
                feasible_action_disagreements=difficult,tolerance_errors=errors,optimistic_filter=proof,
                misidentified_concrete_station_examples=failures)
    archive.close()
    put(HERE/"prediction-results.json",dict(freeze=sha(HERE/"freeze.json"),scopes=results))
    print({k:v["active_states"] for k,v in results.items()})


if __name__=="__main__":
    torch.set_num_threads(1);main()
