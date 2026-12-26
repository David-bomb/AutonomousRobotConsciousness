"""Preregistered matched selection, one independent complete stock episode per policy and geometry."""
from collections import Counter
from functools import lru_cache
import json
import os
import sys
import time
import numpy as np
import torch
from seq_banks import HERE,RUN,CONTACT,rows,put,sha
import seq_policy as P
from seq_data import level,step
from maze.environment import Environment,Status
F=P.F
GRID={"safe":[5.5,.17,1.3,1.2,.80],"mid":[9,.10,.85,1.,1.0],"open":[13,.055,.5,.85,1.1],
      "wide":[17,.032,.30,.70,1.25],"early":[10,.090,.8,1.,.38],"after":[9,.11,.9,1.05,1.85],
      "post-R":[10,.10,.85,1.,1.55,0.,0.],"pre-and-R":[10,.095,.85,1.,1.5,1.,0.]}
DEST=RUN/"service-sequence/second-contact"
def register():
    put(HERE/"selection-plan-final.json",dict(primary="long",separate_matched_grids=GRID,training_horizons=["short","long"],
        initial_registration=sha(HERE/"selection-plan.json"),reserve_range_registration=sha(HERE/"selection-plan-v2.json"),
        amendment="Before fitting and before any pick or held trips, append the same two R-focused public-memory gates for both horizons. On archive-fit alone, 224 after-R vs 7 after-F action pairs differed in success to the opposite type. Both preceding registrations are retained.",
        pick_rule=["maximum complete successes","fewest preceding contact-model successes lost","fewest changes against contact","declared order"],
        constraints="Short endpoint and timing are censored on every post-first-service fork. Both models share identical physical siblings, geometry splits, initializations, update batches, architecture, optimizer and action prior; long uses opposite service or death/goal. No actual service counter enters inference.",
        held=["W9","contact","long","short","short-fixed","long-pre","long-post"],
        held_controls="Short independently tuned; short-fixed uses the identical chosen long scoring parameters. Long-pre/long-post gate on public memory around visible station cells.",
        hashes={n:sha(HERE/n) for n in ("seq_banks.py","seq_features.py","seq_policy.py","seq_data.py","seq_fit.py","seq_trials.py","bank-registration.json","training-extension.json")}))

def networks():
    meta=json.loads((HERE/"fit.json").read_bytes());nets={"short":[],"long":[]}
    for entry in meta["models"].values():
        f=HERE/entry["weights"];assert sha(f)==entry["sha256"];data=torch.load(f,weights_only=True,map_location="cpu")
        net=P.SequenceNet(data["width"]);net.load_state_dict(data["state"]);nets[entry["horizon"]].append(net.eval().requires_grad_(False))
    return nets

def trip(lvl,callback):
    e=Environment(lvl,health_period=2);pair=(None,None);actions=bytearray();first=None;second=None;contact_events=[];changes=[]
    public_phases=Counter();compared_after=0
    while e.status is Status.RUNNING:
        v=e.view;true_phase="both" if second else first["kind"] if first else "pre"
        seen=F.phase(v);base=F.ordinary(v,pair);out=callback(v,pair);assert out.shape==(8,) and np.isfinite(out).all()
        a=int(out.argmax());old=int(base.argmax())
        if second:assert np.array_equal(out,base) or callback==F.parent.reference;compared_after+=1
        if a!=old:changes.append([e.steps,true_phase,seen,old,a,v.fuel,v.health,v.fuel_distance,v.repair_distance])
        public_phases[f"{true_phase}/{seen}"]+=1;actions.append(a);pair,hit=step(e,a)
        if not second and hit:
            touch=dict(kind=hit,step=e.steps,position=list(e.position),fuel=e.fuel,health=e.health,status=e.status.name)
            contact_events.append(touch)
            if first is None:first=touch
            elif hit!=first["kind"]:second=touch
    return dict(actions=actions.hex(),steps=e.steps,status=e.status.name,terminal=[*e.position,e.fuel,e.health],first=first,second=second,
                initial_services=contact_events,refuels=e.refuels,repairs=e.repairs,changes=changes,phase_counts=public_phases,checked_after=compared_after)

def run(split,part=0,parts=1):
    target=HERE/split;target.mkdir(exist_ok=True);start=time.monotonic()
    if split=="pick":models=networks()
    else:
        seal=json.loads((HERE/"freeze.json").read_bytes());payload={k:(HERE/v["file"]).read_bytes() for k,v in seal["arms"].items()}
        for k,v in seal["arms"].items():assert sha(HERE/v["file"])==v["sha256"]
    for i,r in enumerate(rows(split)[part::parts],1):
        file=target/(r["name"]+".json")
        if file.is_file():continue
        callbacks={"W9":F.parent.reference,"contact":F.ordinary};lv=level(r)
        if split=="pick":
            cached={h:lru_cache(4096)(lambda v,p,h=h:P.estimate(models[h],v,p)) for h in models}
            for h in models:
                for label,cfg in GRID.items():
                    def decide(v,p,h=h,cfg=cfg):
                        return F.ordinary(v,p) if F.phase(v)==3 else P.choose_scores(cached[h](v,p),cfg)
                    callbacks[h+"-"+label]=decide
        else:
            for k,raw in payload.items():
                controller=P.load(raw);callbacks[k]=lambda v,p,c=controller:c.scores(v)
        result={k:trip(lv,fn) for k,fn in callbacks.items()}
        put(file,dict(name=r["name"],geometry=r["geometry"],tier=r["tier"],arms=result))
        if split=="pick":
            for cache in cached.values():cache.cache_clear()
        F.clear()
        if i in (1,5) or i%20==0:print(split,part,i,round(time.monotonic()-start,1),flush=True)

def freeze():
    plan=json.loads((HERE/"selection-plan-final.json").read_bytes());assert all(sha(HERE/n)==h for n,h in plan["hashes"].items())
    rr=[json.loads((HERE/"pick"/(r["name"]+".json")).read_bytes())["arms"] for r in rows("pick")]
    table={}
    for key in rr[0]:
        success=[r[key]["status"]=="SUCCESS" for r in rr];base=[r["contact"]["status"]=="SUCCESS" for r in rr]
        table[key]=dict(wins=sum(success),gain=sum(s and not b for s,b in zip(success,base)),loss=sum(b and not s for s,b in zip(success,base)),
                        changes=sum(len(r[key]["changes"]) for r in rr))
    def choose(h):
        def rank(label):
            rec=table[h+"-"+label];return rec["wins"],-rec["loss"],-rec["changes"]
        return max(GRID,key=rank)
    best={h:choose(h) for h in ("long","short")};models=networks();arms={}
    for name,h,c,scope in (("long","long",best["long"],"all"),("short","short",best["short"],"all"),("short-fixed","short",best["long"],"all"),
                           ("long-pre","long",best["long"],"pre"),("long-post","long",best["long"],"post")):
        path=HERE/("frozen.pt" if name=="long" else name+".pt")
        if not path.exists():torch.save(dict(width=models[h][0].width,states=[q.state_dict() for q in models[h]],config=GRID[c],scope=scope),path)
        checked=P.load(path.read_bytes());assert checked.cfg==GRID[c] and checked.scope==scope
        assert all(torch.equal(v,m.state_dict()[k]) for x,m in zip(models[h],checked.models) for k,v in x.state_dict().items())
        arms[name]=dict(file=path.name,sha256=sha(path),config=GRID[c],scope=scope)
    put(HERE/"freeze.json",dict(primary="long",winners=best,arms=arms,table=table,fit=sha(HERE/"fit.json"),plan=sha(HERE/"selection-plan-final.json")))
    previous=json.loads((CONTACT/"seal.json").read_bytes());rel=lambda p:os.path.relpath(p,DEST).replace("\\","/")
    files={rel((CONTACT/k).resolve()):v for k,v in previous["files"].items()}
    assert all(sha((CONTACT/k).resolve())==v for k,v in previous["files"].items())
    files.update({rel(CONTACT/"seal.json"):sha(CONTACT/"seal.json"),**{n:sha(HERE/n) for n in ("seq_policy.py","seq_features.py","frozen.pt")}})
    put(HERE/"seal.json",dict(entry="seq_policy",weights="frozen.pt",pythonpath=["."],files=files,
        extra_train={rel((CONTACT/k).resolve()):v for k,v in previous["extra_train"].items()}))
    print(best,table["W9"],table["contact"],table["long-"+best["long"]],table["short-"+best["short"]],sha(HERE/"seal.json"),flush=True)
if __name__=="__main__":
    torch.set_num_threads(1);arg=sys.argv[1]
    if arg=="register":register()
    elif arg=="freeze":freeze()
    else:run(arg,*(map(int,sys.argv[2:])))
