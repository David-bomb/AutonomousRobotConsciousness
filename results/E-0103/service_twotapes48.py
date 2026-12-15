"""Перенос пар успешных изменений в совместимые примеры без повышения объёма памяти."""
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
import torch

from protocol import HERE,digest,course,read
from service_leaf_training import policy
from service_postskills48 import source,SOURCE
from service_skilltapes48 import verify as prior,OUT as SINGLE
from service_secondskills48 import OUT as TRIAL
from policy_impl import batch,encode

OUT=HERE/"twotapes48"

def rows_of(i,row,record):
    ride=course.CourseRide(row)
    visible=False
    seen={}
    conflict=False
    seq=[]
    fields=[]
    changes=record["changes"]
    assert len(changes)==2 and changes[0]<changes[1]
    t=record["ride"]
    assert record["task"]==row["task_id"] and t["name"]==row["name"] and t["success"]
    for j,c in enumerate(t["commands"]):
        view=ride.view()
        conflict|=seen.get(view,int(c))!=int(c)
        seen[view]=int(c)
        seq.append(encode(view))
        near=any("F"in line or "R"in line for line in view.window)
        visible|=near
        fields.append((i,j,int(c),int(j in changes),2,row["group"],row["band"],int(visible),int(near),t["actual_return"]))
        assert ride.step(int(c))[1]==(j+1==t["steps"])
    assert ride.record()==t
    return conflict,seq,fields

def features(net,seq,fields):
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    try:q=torch.cat([net(*batch(seq[j:j+32],"cpu")) for j in range(0,len(seq),32)])
    finally:hook.remove()
    x=torch.cat(captured)
    raw=np.array(fields)
    arrays={k:raw[:,j].astype(np.int64 if k!="reward" else np.float32)for j,k in enumerate(("index","step","action","change","amount","group","band","seen","near","reward"))}
    assert np.array_equal(q.argmax(1).numpy()!=arrays["action"],arrays["change"]>0)
    arrays.update(q=q.numpy(),head=x.numpy())
    return arrays

def verify():
    receipt=read(OUT/"result.json")
    assert receipt["registration"]==digest(OUT/"registration.json")and receipt["selected"]==digest(OUT/"selected.json")
    assert receipt["data"]==digest(OUT/"views.npz")
    spec=read(OUT/"registration.json")
    assert spec["driver"]==digest(Path(__file__))and spec["trial"]==digest(TRIAL/"result.json")
    assert spec["actor"]==digest(SOURCE/"weights.pt")and spec["base"]==digest(SINGLE/"close/result.json")
    with np.load(OUT/"views.npz",allow_pickle=False)as data:return {k:torch.from_numpy(data[k])for k in data.files}

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    rows,_=source()
    x=prior("close")
    scores=read(TRIAL/"result.json")
    assert scores["registration"]==digest(TRIAL/"registration.json") and read(TRIAL/"registration.json")["actor"]==digest(actor)
    assert scores["selected"]==digest(TRIAL/"selected.json")
    course.register(OUT/"registration.json",dict(driver=digest(Path(__file__)),actor=digest(actor),trial=digest(TRIAL/"result.json"),
        base=digest(SINGLE/"close/result.json"),ordered=digest(HERE/"service_secondskills48.py"),one=digest(HERE/"service_skilltapes48.py"),
        train=digest(HERE/"service-skills-v1/train.json"),
        design="On the additional service training bank, reuse all original and selected one-change successes from the close set. Inspect every two-change success. Exclude self-conflicting trajectories and conflicting exact 627-dimensional inputs with prior labels. Select one per remaining parent by actual return then shorter length. Store only ordinary features and measured successful outcomes, no planner, validation or resource input."))
    net=policy(actor,"cpu")
    old=set(x["index"].tolist())
    labels={}
    counts=Counter()
    for vec,a in zip(x["head"].numpy(),x["action"].tolist(),strict=True):
        key=vec.tobytes()
        assert labels.get(key,a)==a
        labels[key]=a
    selected=[]
    arrays=[]
    details=[]
    for f,h in sorted(scores["files"].items()):
        if (HERE/"verified-target.json").exists():return
        path=TRIAL/f
        assert digest(path)==h
        i=int(f.split(".")[0])
        assert i not in old and rows[i]["required"]
        raw=json.loads(gzip.decompress(path.read_bytes()))
        assert raw["task"]==rows[i]["task_id"]
        options=[]
        before=0
        conflicts=0
        for j,c,items in raw["trials"]:
            for k,d,t in items:
                if not t["success"]:continue
                before+=1
                assert int(t["commands"][j])==c and int(t["commands"][k])==d
                rec=dict(task=raw["task"],changes=[j,k],ride=t)
                conflict,seq,fields=rows_of(i,rows[i],rec)
                if conflict:conflicts+=1
                else:options.append((rec,seq,fields))
        counts.update(maps=1,solved=int(before>0),wins=before,contradictions=conflicts,only_conflicting=int(before>0 and not options))
        included=False
        for rec,seq,fields in sorted(options,key=lambda item:(-item[0]["ride"]["actual_return"],item[0]["ride"]["steps"])):
            vals=features(net,seq,fields)
            new={}
            for v,a in zip(vals["head"],vals["action"],strict=True):
                key=v.tobytes()
                if labels.get(key,a)!=a or new.get(key,a)!=a:break
                new[key]=a
            else:
                labels.update(new)
                selected.append(dict(parent=i,**rec))
                arrays.append(vals)
                counts.update(accepted=1,steps=len(fields))
                included=True
                break
            counts.update(conflicts_in_head=1)
        details.append(dict(parent=i,wins=before,contradictions=conflicts,included=included))
    assert counts["solved"]==scores["counts"]["total"]["solved"]and counts["wins"]==scores["counts"]["total"]["wins"]
    assert counts["maps"]==507 and counts["accepted"]==len(arrays)>0
    data={k:np.concatenate([x[k].numpy()]+[v[k]for v in arrays])for k in x}
    assert np.array_equal(data["q"].argmax(1)!=data["action"],data["change"]>0)
    assert np.array_equal(data["near"]>0,data["head"][:,552:615].reshape(-1,9,7)[:,:,5:].sum((1,2))>0)
    assert data["change"].sum()==252+2*counts["accepted"]
    assert len(set(data["index"]))==480+counts["accepted"]
    assert (data["group"][data["amount"]==2]<4).all()
    counts.update(total_steps=len(data["action"]),total_tapes=len(set(data["index"])),total_changes=int(data["change"].sum()))
    dest=OUT/"views.npz"
    if not dest.exists():
        temp=OUT/"views-tmp.npz"
        np.savez(temp,**data)
        temp.replace(dest)
    course.register(OUT/"selected.json",dict(new=selected,stats=details))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,data=digest(dest),selected=digest(OUT/"selected.json")))
    assert all(np.array_equal(v.numpy(),data[k])for k,v in verify().items())
    print(dict(counts),flush=True)

if __name__=="__main__":main()
