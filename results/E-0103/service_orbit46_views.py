"""Восемь наборов естественных наблюдений. Ограничения на всей истории побед, перенос по общему префиксу."""
from collections import Counter
import numpy as np
from pathlib import Path
import torch

from service_orbit46 import OUT as TRIAL,SOURCE,MAPS,KEYS
from service_leaf_training import policy
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from policy_impl import batch,encode
from rotation_probe import transformed

OUT=HERE/"orbit46-views"

def divergence(row,tape,winners,g):
    key={}
    for v in winners.values():
        native=v["record"]
        commands=[MAPS[g][int(c)] for c in native["commands"]]
        j=next(i for i,(c,b) in enumerate(zip(commands,tape["commands"])) if c!=int(b))
        a=commands[j]
        if (j,a) not in key or native["actual_return"]>key[j,a][0]["actual_return"]:
            key[j,a]=native,commands
    r={}
    checked=0
    for (j,a),(native,cmds) in key.items():
        env=course.CourseRide(row)
        for i,c in enumerate(cmds):
            assert env.step(c)[1]==(i+1==len(cmds))
        actual=env.record()
        assert all(actual[k]==native[k] for k in KEYS)
        checked+=len(cmds)
        r.setdefault(j,np.zeros(8,np.float32))[a]=native["actual_return"]
    return r,checked

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    base=read(TRIAL/"result.json")
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert digest(TRIAL/"registration.json")==base["registration"] and read(TRIAL/"registration.json")["actor"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        baseline=digest(TRIAL/"result.json"),orientation=digest(HERE/"rotation_probe.py"),
        design="For all eight immutable train orientations record every input in the policy's own 2873 successful train rides. For every losing orientation of a parent with a successful other orientation, replay transferred winning demonstrations fully in the target orientation. Store first differing suggestion independently per action and confirm matching prior commands. No labels from private resources or held-outs."))
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==960 and all("train" in row["name"] for row in rows)
    by_name={v["task_id"]:i for i,v in enumerate(rows)}
    net=policy(actor,"cpu")
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    hashes={}
    counts=Counter()
    for file,h in base["files"].items():
        if (HERE/"verified-target.json").exists():return
        f=TRIAL/file
        assert digest(f)==h
        path=OUT/(f.stem+".npz")
        if not path.exists():
            features=[]
            targets=[]
            actions=[]
            won=[]
            turns=[]
            steps=[]
            parents=[]
            verification=0
            for tid,v in read(f).items():
                if not v["success"]:continue
                idx=by_name[tid]
                for g,t in enumerate(v["records"]):
                    row=transformed(rows[idx],g%4,g>=4) if g else rows[idx]
                    assert row["name"]==t["name"]
                    env=course.CourseRide(row)
                    if t["success"]:r={}
                    else:
                        r,n=divergence(row,t,v["success"],g)
                        verification+=n
                    last=t["steps"]-1 if t["success"] else max(r)
                    for j,c in enumerate(t["commands"]):
                        if j>last:break
                        if t["success"] or j in r:
                            features.append(encode(env.view()))
                            targets.append(r.get(j,np.zeros(8,np.float32)))
                            actions.append(int(c))
                            won.append(bool(t["success"]))
                            turns.append(g)
                            steps.append(j)
                            parents.append(idx)
                        assert env.step(int(c))[1]==(j+1==t["steps"])
                    if t["success"]:assert env.record()==t
            if not features:continue
            captured.clear()
            q=torch.cat([net(*batch(features[j:j+32],"cpu")) for j in range(0,len(features),32)])
            feat=torch.cat(captured)
            captured.clear()
            assert q.argmax(1).tolist()==actions
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,head=feat.numpy(),q=q.numpy(),r=np.stack(targets),action=actions,won=won,g=turns,step=steps,index=parents,verification=verification)
            tmp.replace(path)
        hashes[path.name]=digest(path)
        with np.load(path,allow_pickle=False) as z:
            w=z["won"]
            assert np.array_equal(~w,z["r"].max(1)>0)
            assert not (z["r"][np.arange(len(w)),z["action"]]>0).any()
            assert z["head"].shape==(len(w),627)
            counts.update(wins=int((w&(z["step"]==0)).sum()),anchors=int(w.sum()),targets=int((~w).sum()),
                          native_targets=int((~w&(z["g"]==0)).sum()),verified=int(z["verification"]))
        if int(f.stem)%80==0:print(f.stem,dict(counts),flush=True)
    hook.remove()
    assert counts["anchors"]==base["counts"]["verified"] and counts["wins"]==base["counts"]["wins"]
    assert counts["native_targets"]==208
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,files=hashes))
    print(dict(counts),flush=True)

if __name__=="__main__":main()
