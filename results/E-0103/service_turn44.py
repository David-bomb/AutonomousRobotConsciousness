"""Смена ориентации весов одного Navigator. Никаких преобразований во время вывода."""
from pathlib import Path
import sys
import torch
import numpy as np
from unittest.mock import patch

from protocol import HERE, SEED,course,digest,read
from frontier_data import FOLDER
from frontier import probes
import measure
from policy_impl import Navigator,encode,batch
from rotation_probe import transformed,action_map
from service_cycle44 import LEADER,RUNS
import service_window_training as base
from service_window_training import ONLINE,TARGET,state
from verify_series import evaluate

OUT=HERE/"turn44"
ARMS=tuple(range(1,8))

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(LEADER/"weights.pt"),turns=ARMS,
        control=digest(HERE/"related44/complete.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        code={f:digest(HERE/f) for f in ("rotation_probe.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Probe directional specialization of 44 by applying all 7 nonidentity square orientations to weights before training. Transform kernels, region indices, window and previous action and output rows. Change signs of coordinate columns with corresponding intercept. Integer region partition is asymmetric where axes reversed are not divisible by four. Synthetic parents are initializers, not exact symmetries in that case. No extra inference calls or altered inputs. Compare original GRPO results for 44 from phase 93 to fresh restricted GRPO under all orientations. Identical online updates allowed only for F/R columns. If any online score beats 44, repeat best and direct 44 with new seed through best result. Stop on independently verified online dev>=50.")
    course.register(OUT/"registration.json",spec)

def turn(t,g):
    return torch.rot90(t.flip(-1) if g>=4 else t,-(g%4),(-2,-1))

def rotated(state,g):
    out={k:w.clone() for k,w in state.items()}
    for i in range(3):
        k=f"layers.{i}.weight"
        out[k]=turn(state[k],g)
    w=state["head.0.weight"]
    u=out["head.0.weight"]
    u[:,:512]=turn(w[:,:512].reshape(128,32,4,4),g).reshape(128,512)
    u[:,552:615]=turn(w[:,552:615].reshape(128,3,3,7).permute(0,3,1,2),g).permute(0,2,3,1).reshape(128,63)
    rot=np.diag([-1 if g>=4 else 1,1])
    for _ in range(g%4):rot=np.array([[0,-1],[1,0]])@rot
    for j in range(2):
        i=int(abs(rot[:,j]).argmax())
        sign=int(rot[i,j])
        for k in (544,546):u[:,k+i]=sign*w[:,k+j]
        if sign<0:out["head.0.bias"]+=w[:,544+j]
    p=torch.tensor(action_map(g%4,g>=4))
    u[:,615+p]=w[:,615:623]
    for k in ("head.2.weight","head.2.bias"):out[k][p]=state[k]
    return out

@torch.inference_mode()
def check():
    torch.set_num_threads(1)
    assert read(LEADER/"dev-native-cpu-replay.json")["weights"]==digest(LEADER/"weights.pt")
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==960 and all("train" in x["name"] for x in rows)
    cases={}
    for fn,h in read(RUNS/"leader/result.json")["files"].items():
        assert digest(RUNS/"leader"/fn)==h
        for t in read(RUNS/"leader"/fn):cases[t["name"]]=t
    def regular(x):return len(x["grid"])%4==0 and len(x["grid"][0])%4==0
    chosen=[x for b in (True,False) for x in [v for v in rows if regular(v)==b][::5][:12]]
    assert len(chosen)==24
    for b in ONLINE:
        folder=HERE/"runs"/f"grpo-g4-related44-leader-s{SEED}-elite-transfer"/str(b)
        s=read(folder/"summary.json")
        assert s["dev"]==44 and s["config"]["source_weights"]==digest(LEADER/"weights.pt")
        assert base.diff(state(LEADER),state(folder))>0
    src=state(LEADER)
    assert all(torch.equal(w,src[k]) for k,w in rotated(src,0).items())
    def evaluate_on(sd,vs):
        net=Navigator()
        net.load_state_dict(sd)
        return torch.cat([net(*batch(vs[j:j+32],"cpu")) for j in range(0,len(vs),32)])
    checks={}
    for g in range(8):
        p=action_map(g%4,g>=4)
        sd=rotated(src,g)
        new=[]
        flags=[]
        for row in chosen:
            env=course.CourseRide(transformed(row,g%4,g>=4))
            for i,c in enumerate(cases[row["name"]]["commands"][:12]):
                if i in (0,1,4,11):
                    new.append(encode(env.view()))
                    flags.append(regular(row))
                env.step(p[int(c)])
        q=evaluate_on(sd,new)[:,p]
        if not g:reference=q
        diff=(q-reference).abs().amax(1)
        good=diff[flags]
        assert float(good.max())<.0002
        checks[g]=dict(rows=len(new),regular=len(good),max_regular=float(good.max()),max_all=float(diff.max()),
                       decisions_differ=int((q.argmax(1)!=reference.argmax(1)).sum()))
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,regular_train=sum(map(regular,rows))))
    print(checks,flush=True)

def synthesize(g):
    folder=OUT/f"g{g}"/"models/warm/1"
    sd=rotated(state(LEADER),g)
    cfg=dict(orientation=g,budget=0,registration=digest(OUT/"registration.json"))
    course.register(folder/"config.json",cfg)
    net=Navigator()
    net.load_state_dict(sd)
    net.eval().cuda()
    saved=folder/"weights.pt"
    if not saved.exists():course.trainer.freeze(net,saved)
    assert all(torch.equal(v,sd[k]) for k,v in state(folder).items())
    if not (folder/"summary.json").exists():
        with torch.inference_mode():s=measure.measure(net,saved,folder)
        s.update(config=cfg,probe=probes(folder,saved,read(FOLDER/"probe.json")))
        course.register(folder/"summary.json",s)
    s=measure.prepared(folder,cfg,None,None,label="weight-turn-measured")
    stages={x["name"]:x for x in course.bank("stage")}
    ids={"dev":{x["name"] for x in course.assess_rows("dev")},"stage":set(stages)}
    assert evaluate(folder,s,ids,stages)==digest(saved)
    return dict(arm=f"g{g}",step=1,prep_updates=0,dev=s["dev"],stage=s["stage"],weights=s["weights"],held=s["probe"]["native"]["wins"])

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"cycle44-training/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    picks={f"turn44-g{g}":synthesize(g) for g in ARMS}
    course.register(OUT/"nominations.json",dict(points=picks))
    results=[]
    repeat=[]
    with patch.object(base,"PARENT",LEADER),patch.object(base,"OUT",OUT):
        for b in ONLINE:
            for tag,p in picks.items():
                results.append(base.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>44:
            for b in ONLINE:
                for tag,p in [("turn44-g0",dict(step=0,weights=digest(LEADER/"weights.pt"))),(best["origin"],picks[best["origin"]])]:
                    repeat.append(base.online(tag,p,b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
