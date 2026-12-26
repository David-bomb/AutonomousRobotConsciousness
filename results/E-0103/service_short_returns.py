"""Первое отклонение от маршрута фазы 176 на парных учебных банках по 500 карт."""
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
import sys
import torch

from service_post48 import capture
from service_near48 import collect
from service_leaf_training import policy
from protocol import HERE,course,read,digest
from service_orbit46 import project
from review_revision import active_registration
from service_short_reference import counts, ACTOR as SOURCE, OUT as TRIAL, SHORT, BASE, decks, pack

ROOT=HERE/"short-returns-v1"
FOLDERS={"short":SHORT,"long":BASE}
N=500


def source(mode):
    rows=pack(decks("train")[mode])
    meta=active_registration(TRIAL/"registration.json")
    assert meta["actors"]["winner"]==digest(SOURCE/"weights.pt") and meta["checks"]==digest(SHORT/"checks.json")
    if meta["driver"]!=digest(HERE/"service_short_reference.py"):
        raise ValueError("Different reference policy evaluator")
    full=read(TRIAL/"result.json")
    assert full["registration"]==digest(TRIAL/"registration.json")
    root=TRIAL/"winner"/"train"/mode
    assert full["results"]["winner"]["train"][mode]["file"]==digest(root/"result.json")
    record=read(root/"result.json")
    assert record["registration"]==full["registration"] and record["weights"]==meta["actors"]["winner"]
    assert len(set(m["task_id"]for m in rows))==len(rows)==N
    tapes=[]
    for start in range(0,N,20):
        f=root/f"{start:04d}.json"
        assert record["files"][f.name]==digest(f)
        block=read(f)
        if (block["weights"]!=record["weights"] or block["registration"]!=record["registration"]
                or len(block["rides"])!=20):
            raise ValueError(f"Changed reference block: {f}")
        tapes.extend(block["rides"])
    assert all(t["name"]==m["name"]and "-train-"in m["name"]for t,m in zip(tapes,rows,strict=True))
    if counts(rows,tapes)!=record["counts"]:
        raise ValueError("Wrong service training counts")
    return rows,tapes


def mask(z):
    return np.arange(8)[None]!=z["action"][:,None]

def merged(root,files):
    batches=[]
    for start in range(0,N,20):
        f=root/f"{start:04d}.npz"
        assert digest(f)==files[f.name]
        with np.load(f,allow_pickle=False)as data:batches.append({k:data[k]for k in data.files})
    z={k:np.concatenate([v[k]for v in batches])for k in batches[0]}
    assert z["head"].shape==(len(z["step"]),627) and np.array_equal(z["q"].argmax(1),z["action"])
    assert np.array_equal(z["index"][z["step"]==0],np.arange(N))
    return z

@torch.inference_mode()
def main(mode):
    FOLDER=FOLDERS[mode]
    g=0
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    root=ROOT/mode
    if (HERE/"verified-target.json").exists():return
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert read(SOURCE/"summary.json")["dev"]==49
    course.register(root/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        actor_collection=digest(TRIAL/"registration.json"),baseline=digest(TRIAL/"winner"/"train"/mode/"result.json"),mode=mode,bank_helper=digest(HERE/"service_short_reference.py"),cache=digest(HERE/"service_post48.py"),collector=digest(HERE/"service_near48.py"),helper=digest(HERE/"teacher_fork_probe.py"),
        verify=digest(HERE/"service_orbit46.py"),rotation=g,alternatives_per_view=7,design="Use frozen actor 176 on the 500 matched train maps of the specified detour course. Use each original complete greedy tape from the course audit. Execute all seven alternatives on every observation before first repeated public state. Each single substitution is followed immediately by the original greedy policy until physical termination, no change to reward or task. Verify each successful tape from the original start. No new assessment, no updates."))
    rows,tapes=source(mode)
    original=rows
    net=policy(actor,"cpu")
    hashes={}
    for start in range(0,len(rows),20):
        if (HERE/"verified-target.json").exists():return
        path=root/f"{start:04d}.npz"
        if not path.exists():
            features=capture(net,rows,tapes,start)
            tmp=path.with_suffix(".tmp.npz")
            np.savez(tmp,**features)
            tmp.replace(path)
        hashes[path.name]=digest(path)
        if start%200==0:print("capture",start,flush=True)
    z=merged(root,hashes)
    allowed=mask(z)
    after=allowed.copy()
    assert int(allowed[z["step"]==0].sum())==N*7
    counts=Counter(states=len(z["step"]))
    reward=np.zeros_like(z["q"])
    for i,(row,tape) in enumerate(zip(rows,tapes,strict=True)):
        if (HERE/"verified-target.json").exists():return
        idx=np.flatnonzero(z["index"]==i)
        assert np.array_equal(z["step"][idx],np.arange(len(idx)))
        if tape["success"]:
            assert len(idx)==tape["steps"]
            reward[idx[-1],z["action"][idx[-1]]]=tape["actual_return"]
        f=root/f"{i:04d}.json.gz"
        if not f.exists():
            records=collect(net,row,tape,z["step"][idx],after[idx])
            tmp=f.with_suffix(".tmp")
            obj=dict(task=row["task_id"],records=records)
            tmp.write_bytes(gzip.compress(json.dumps(obj,separators=(",",":")).encode(),compresslevel=3,mtime=0))
            tmp.replace(f)
        hashes[f.name]=digest(f)
        saved=json.loads(gzip.decompress(f.read_bytes()))
        assert saved["task"]==row["task_id"]
        rec=saved["records"]
        assert [x[:2]for x in rec]==np.argwhere(allowed[idx]).tolist()
        seen=set()
        kind="retain" if tape["success"] else "rescue"
        for step,a,t in rec:
            assert t["name"]==row["name"] and t["commands"].startswith(tape["commands"][:step]+str(a))
            assert t["steps"]==len(t["commands"])
            assert .85<=t["actual_return"]<=1 if t["success"] else t["actual_return"]==0.
            reward[idx[step],a]=t["actual_return"]
            counts.update(alternatives=1,commands=t["steps"],shared_prefix=step,wins=t["success"])
            counts.update({kind+"_attempt":1,kind+"_win":t["success"],kind+"_later_win":int(step>0)*t["success"]})
            counts.update(new_alternatives=1,new_commands=t["steps"]-step)
            if t["success"]:
                seen.add(step)
                projected=project(original[i],t,g)
                assert projected["success"]
                if not g:assert projected==t
        counts.update(maps=1,original=tape["success"])
        counts.update({kind+"_parents":int(bool(seen)),kind+"_first":int(0 in seen),kind+"_later":int(any(seen))})
        if i%50==0:print(g,i,dict(counts),flush=True)
    assert counts["maps"]==N and counts["alternatives"]==int(allowed.sum()) and counts["original"]==sum(t['success']for t in tapes)
    assert np.count_nonzero(reward)==counts['original']+counts["wins"]
    f=root/"returns.npy"
    if not f.exists():
        tmp=root/"writing.npy"
        np.save(tmp,reward)
        tmp.replace(f)
    assert np.array_equal(reward,np.load(f,allow_pickle=False))
    course.register(root/"result.json",dict(registration=digest(root/"registration.json"),counts=counts,files=hashes,data=digest(f)))
    print(dict(counts),flush=True)

def verified(mode):
    OUT=ROOT/mode
    FOLDER=FOLDERS[mode]
    rows,tapes=source(mode)
    rec=read(OUT/"result.json")
    reg=active_registration(OUT/"registration.json")
    if (rec["registration"]!=digest(OUT/"registration.json") or reg["code"]!=digest(Path(__file__))
            or reg["bank_helper"]!=digest(HERE/"service_short_reference.py")
            or reg["actor"]!=digest(SOURCE/"weights.pt") or reg["train"]!=digest(FOLDER/"train.json")
            or reg["mode"]!=mode or reg["baseline"]!=digest(TRIAL/"winner"/"train"/mode/"result.json")
            or reg["actor_collection"]!=digest(TRIAL/"registration.json")
            or rec["data"]!=digest(OUT/"returns.npy")
            or any(digest(OUT/f)!=h for f,h in rec["files"].items())):
        raise ValueError(f"Changed short return inputs for {mode}")
    data=merged(OUT,rec["files"])
    valid=torch.as_tensor(mask(data))
    z={k:torch.from_numpy(v)for k,v in data.items()}
    a=z["action"]
    idx=z["index"]
    b=torch.where(z["step"]==0)[0]
    assert torch.equal(idx[b],torch.arange(N))
    assert torch.equal(z["step"],torch.arange(len(idx))-b[idx])
    r=torch.from_numpy(np.load(OUT/"returns.npy",allow_pickle=False))
    end=torch.cat((b[1:]-1,torch.tensor([len(idx)-1])))
    expected=torch.tensor([p["actual_return"]for p in tapes])
    base=torch.zeros_like(r)
    base[end,a[end]]=expected
    diff=r-base
    assert (diff>=0).all() and (r<=1.).all() and not diff[~valid].any()
    assert int((diff>0).sum())==rec["counts"]["wins"] and torch.equal(z["won"]>0,expected[idx]>0)
    diff[z["won"]>0]=0
    return z,(a,b[idx],r),base+diff

if __name__=="__main__":
    assert sys.argv[1:] and all(p in FOLDERS for p in sys.argv[1:])
    for name in sys.argv[1:]:
        if (HERE/"verified-target.json").exists():break
        main(name)
        if (ROOT/name/"result.json").exists():verified(name)
