"""Короткие исправления и полные успешные маршруты только с учебных развилок 4 и 5."""
from collections import Counter
import torch
import numpy as np
from pathlib import Path
from service_secondfork48 import original,SOURCE,OUT as SECOND
from service_forkgrade48 import OUT as FIRST
from protocol import HERE,digest,course,read
from service_leaf_training import policy
from policy_impl import batch,encode

OUT=HERE/"gradebank48"

def select():
    assert read(SECOND/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    result=read(SECOND/"result.json")
    assert result["registration"]==digest(SECOND/"registration.json")
    data={}
    for f,h in result["files"].items():
        assert digest(SECOND/f)==h
        data.update(read(SECOND/f))
    cases=original()
    good=[]
    missed=[]
    for row,j,t,alt,next_step in cases:
        choices=[(t,[]),(alt,[j])]
        if next_step is not None:
            v=data[row["task_id"]+"-"+str(next_step)]
            assert v["rides"][v["greedy"]]==alt
            choices.extend((rec,[j,next_step])for d,rec in enumerate(v["rides"])if d!=v["greedy"])
        tape,changed=max(choices,key=lambda p:(p[0]["actual_return"],-len(p[1])))
        assert tape["name"]==t["name"]==row["name"] and "train" in row["name"]
        if tape["success"]:
            assert .85<=tape["actual_return"]<=1.
            good.append((row,tape,changed))
        else:missed.append(row["name"])
    assert len(good)==328 and len(missed)==12
    return good,missed

def verify():
    receipt=read(OUT/"result.json")
    assert receipt["registration"]==digest(OUT/"registration.json") and read(OUT/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    assert digest(OUT/"selected.json")==receipt["selected"]
    assert digest(OUT/"views.npz")==receipt["features"]
    with np.load(OUT/"views.npz",allow_pickle=False) as t:return {k:torch.from_numpy(t[k]) for k in t.files}

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),baseline=digest(FIRST/"result.json"),
        train=digest(HERE/"train-pools.json"),follow=digest(SECOND/"result.json"),first=digest(HERE/"service_forkgrade48.py"),
        second=digest(HERE/"service_secondfork48.py"),
        design="Training maps only. Choose one physically successful trajectory with highest reward for each solved course parent, prefer fewest deviations from the frozen network on ties. Compare to original network outputs on every chosen public observation. Store reward, actions, order of corrections and step index but no private resource data. CPU replay only."))
    net=policy(actor,"cpu")
    good,missed=select()
    course.register(OUT/"selected.json",dict(records=[dict(task=row["task_id"],ride=t,changes=j)for row,t,j in good],missed=missed))
    inputs=[]
    info=[]
    counts=Counter()
    for i,(row,t,changes)in enumerate(good):
        if (HERE/"verified-target.json").exists():return
        ride=course.CourseRide(row)
        counts["tapes"+str(len(changes))]+=1
        for j,c in enumerate(t["commands"]):
            inputs.append(encode(ride.view()))
            info.append((i,j,int(c),changes.index(j)+1 if j in changes else 0,len(changes),row["stage"],t["actual_return"]))
            assert ride.step(int(c))[1]==(j+1==t["steps"])
        assert ride.record()==t
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    q=torch.cat([net(*batch(inputs[j:j+32],"cpu")) for j in range(0,len(inputs),32)])
    hook.remove()
    x=torch.cat(captured)
    values=np.array(info)
    arrays={k:values[:,i].astype(np.int64 if k!="reward" else np.float32)for i,k in enumerate(("index","step","action","change","amount","phase","reward"))}
    diff=q.argmax(1).numpy()!=arrays["action"]
    assert np.array_equal(diff,arrays["change"]>0)
    assert counts==Counter(tapes0=80,tapes1=168,tapes2=80)
    arrays.update(q=q.numpy(),head=x.numpy())
    dest=OUT/"views.npz"
    if not dest.exists():
        tmp=OUT/"views-temp.npz"
        np.savez(tmp,**arrays)
        tmp.replace(dest)
    with np.load(dest,allow_pickle=False)as data:
        assert all(np.array_equal(data[k],v)for k,v in arrays.items())
    counts.update(steps=len(q),sites=int(diff.sum()),tapes=len(good),missed=len(missed))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),selected=digest(OUT/"selected.json"),counts=counts,features=digest(dest)))
    verify()
    print(counts,flush=True)

if __name__=="__main__":main()
