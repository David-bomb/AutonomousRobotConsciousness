"""Check raw training suffixes against a fresh official wave9 instance and physically re-run published endpoints."""
import hashlib
import importlib.util
import json
import numpy as np
import sys
import torch
from contact_banks import HERE,RUN,GEN,SEEDS,rows,sha,put
from contact_data import level
import contact_policy as local
from maze.environment import Environment,Status
import first_combined as wave9

def new_parent():return wave9.load((RUN/"wave9/selection.json").read_bytes())

def audit_training():
    details=[]
    for split in ("archived","fit","validation"):
        bank=rows(split);positions=sorted({0,5,len(bank)//4,len(bank)//2,3*len(bank)//4,len(bank)-1})
        for i in positions:
            r=bank[i];block=i-i%25;record=json.loads((HERE/"branches"/f"{split}-{block:04}.json").read_bytes())["maps"][i-block]
            assert r["geometry"]==record["geometry"]
            for s in record["states"][::max(1,len(record["states"])-1)]:
                for ac,sibling in s["actions"].items():
                    ctrl=new_parent();e=Environment(level(r),health_period=2)
                    for a in bytes.fromhex(s["baseline_prefix"]):
                        assert int(np.asarray(ctrl.scores(e.view)).argmax())==a
                        e.step(local.MOVES[a]);assert e.status is Status.RUNNING and not(e.refuels or e.repairs)
                    moves=bytes.fromhex(sibling["moves"]);actual=bytearray()
                    for k,a in enumerate(moves):
                        z=np.asarray(ctrl.scores(e.view))
                        if k:assert int(z.argmax())==a
                        else:assert int(z.argmax())==s["selected"] and a==int(ac)
                        assert e.status is Status.RUNNING and not(e.refuels or e.repairs)
                        actual.append(a);e.step(local.MOVES[a])
                    assert e.status is not Status.RUNNING or e.refuels or e.repairs
                    assert [*e.position,e.fuel,e.health]==[*sibling["position"],sibling["fuel"],sibling["health"]]
                    details.append(dict(split=split,index=i,step=s["step"],action=int(ac),length=len(actual),kind=sibling["kind"],action_sha256=hashlib.sha256(actual).hexdigest()))
    put(HERE/"official-training-replay.json",dict(samples=details,branches=len(details),W9_steps=sum(r["length"]-1 for r in details)))

def check_installed():
    public=RUN/"contact/contact-values";seal=json.loads((public/"seal.json").read_bytes())
    for k,v in seal["files"].items():assert sha((public/k).resolve())==v,k
    spec=importlib.util.spec_from_file_location("installed_contact",public/"contact_policy.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    raw=(public/seal["weights"]).read_bytes();grad=(HERE/"gradient-frozen.pt").read_bytes();samples=[]
    for split in ("hold-1","hold-2"):
        rr=rows(split)
        for i in (0,25,50,75):
            row=rr[i];records=json.loads((HERE/split/(row["name"]+".json")).read_bytes())["arms"]
            for label in ("wave9","contact","gradient"):
                ctrl=new_parent() if label=="wave9" else mod.load(raw if label=="contact" else grad)
                choice=mod.load(raw) if label=="contact" else None;base=new_parent()
                e=Environment(level(row),health_period=2);exp=records[label];dig=hashlib.sha256();after=0
                for a in bytes.fromhex(exp["actions"]):
                    assert e.status is Status.RUNNING;v=e.view;z=np.asarray(ctrl.scores(v));b=np.asarray(base.scores(v))
                    if e.refuels or e.repairs or label=="wave9":assert np.array_equal(z,b);after+=1
                    if choice is not None:assert local.MOVES.index(choice.choose(v))==a
                    assert z.argmax()==a;dig.update(z.astype("<f8").tobytes());e.step(local.MOVES[a])
                assert e.status.name==exp["outcome"] and e.steps==exp["steps"]
                samples.append(dict(split=split,index=i,name=row["name"],arm=label,status=e.status.name,steps=e.steps,
                                    verified_8_score_steps=after,all_scores_sha256=dig.hexdigest()))
    seeds={}
    for split in ("pick","hold-1","hold-2"):
        original=rows(split);GEN.SEED=SEEDS[split]
        for i,(r,saved) in enumerate(zip(GEN.generate(),original,strict=True)):
            r["name"]=f"contact-{SEEDS[split]}-"+r["name"];assert r==saved,(split,i)
        seeds[split]=len(original)
    put(HERE/"package-check.json",dict(seal=sha(public/"seal.json"),runtime_files=len(seal["files"]),physical_episodes=len(samples),
        physical_actions=sum(r["steps"] for r in samples),recreated_generators=seeds,samples=samples))
if __name__=="__main__":
    torch.set_num_threads(1)
    for phase in sys.argv[1:]:
        if phase=="training":audit_training()
        elif phase=="installed":check_installed()
