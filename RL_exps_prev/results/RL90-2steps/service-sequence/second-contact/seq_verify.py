"""Fresh official controller runs, independent of the data collection and selection callbacks."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from seq_banks import HERE,RUN,CONTACT,GEN,SEEDS,rows,sha,put
from contact_data import level
import contact_policy as original_contact
from maze.environment import Environment,Status
import first_combined as wave9
def w9():return wave9.load((RUN/"wave9/selection.json").read_bytes())
def routine(scores):return int(np.asarray(scores).argmax())
def training():
    checks=[]
    for split in ("archive-fit","archive-val","fresh-fit","fresh-val","extended-fit"):
        rr=rows(split)
        for i in (0,9,len(rr)//3,len(rr)//2,3*len(rr)//4,len(rr)-1):
            raw=json.loads((HERE/"branches"/f"{split}-{i-i%10:04}.json").read_bytes())["maps"][i%10]
            assert raw["geometry"]==rr[i]["geometry"];base=bytes.fromhex(raw["baseline"])
            for prior in (None,"F","R"):
                states=[s for s in raw["states"] if s["prior"]==prior]
                if not states:continue
                s=states[(i+len(checks))%len(states)]
                for ak,record in s["actions"].items():
                    ctrl=w9();env=Environment(level(rr[i]),health_period=2);seq=bytes.fromhex(record["moves"])
                    for a in base[:s["step"]]:assert routine(ctrl.scores(env.view))==a;env.step(original_contact.MOVES[a])
                    for j,a in enumerate(seq):
                        assert env.status is Status.RUNNING
                        expected=routine(ctrl.scores(env.view))
                        if j:assert expected==a
                        else:assert expected==s["W9"] and a==int(ak)
                        env.step(original_contact.MOVES[a])
                    d=record["long"];assert [*env.position,env.fuel,env.health,env.status.name]==[*d["position"],d["fuel"],d["health"],d["status"]]
                    checks.append(dict(split=split,geometry=raw["geometry"],prior=prior,step=s["step"],action=int(ak),length=len(seq),end=d,
                                       sha256=hashlib.sha256(seq).hexdigest()))
    put(HERE/"official-training-replay.json",dict(checks=checks,branches=len(checks),ordinary_suffix_steps=sum(c["length"]-1 for c in checks)))
    print("training",len(checks),flush=True)
def installed(split):
    dest=RUN/"service-sequence/second-contact";seal=json.loads((dest/"seal.json").read_bytes())
    assert all(sha((dest/name).resolve())==digest for name,digest in seal["files"].items())
    short_seal=json.loads((dest/"short-seal.json").read_bytes())
    assert all(sha((dest/name).resolve())==digest for name,digest in short_seal["files"].items())
    sys.path.insert(0,str(dest));mod=importlib.import_module("seq_policy")
    assert Path(mod.__file__).resolve()==(dest/"seq_policy.py").resolve() and Path(mod.F.__file__).resolve()==(dest/"seq_features.py").resolve()
    payload=(dest/seal["weights"]).read_bytes();short_payload=(dest/short_seal["weights"]).read_bytes();rr=rows(split);fl=[]
    for i,r in enumerate(rr):
        expected=json.loads((HERE/split/(r["name"]+".json")).read_bytes())["arms"]
        for arm in (("long","short","W9","contact") if i in (0,25,50,75) else ("long","short")):
            if arm=="long":c=mod.load(payload)
            elif arm=="W9":c=w9()
            elif arm=="contact":c=original_contact.load((CONTACT/"frozen.pt").read_bytes())
            else:c=mod.load(short_payload)
            e=Environment(level(r),health_period=2);seq=bytearray()
            while e.status is Status.RUNNING:
                a=mod.MOVES[routine(c.scores(e.view))] if arm=="W9" else c.choose(e.view)
                seq.append(mod.MOVES.index(a));e.step(a)
            target=expected[arm];assert seq.hex()==target["actions"] and e.status.name==target["status"] and e.steps==target["steps"]
            assert [*e.position,e.fuel,e.health]==target["terminal"] and [e.refuels,e.repairs]==[target["refuels"],target["repairs"]]
            fl.append(dict(name=r["name"],geometry=r["geometry"],arm=arm,status=e.status.name,steps=e.steps,action_sha256=hashlib.sha256(seq).hexdigest()))
        mod.F.clear()
    put(HERE/(split+"-official-replay.json"),dict(seal=sha(dest/"seal.json"),runtime_files=len(seal["files"]),episodes=len(fl),steps=sum(r["steps"] for r in fl),
        primary_steps=sum(r["steps"] for r in fl if r["arm"]=="long"),short_steps=sum(r["steps"] for r in fl if r["arm"]=="short"),records=fl))
    print(split,len(fl),flush=True)
def generators():
    seeds={}
    for split,seed in SEEDS.items():
        GEN.SEED=seed;rr=rows(split)
        for generated,expected in zip(GEN.generate(),rr,strict=True):
            generated["name"]="seq-"+str(seed)+"-"+generated["name"];assert generated==expected
        seeds[split]=[seed,len(rr)]
    put(HERE/"seed-replay.json",dict(seeds=seeds,success=True))
if __name__=="__main__":
    torch.set_num_threads(1)
    for s in sys.argv[1:]:
        if s=="training":training()
        elif s=="generators":generators()
        else:installed(s)
