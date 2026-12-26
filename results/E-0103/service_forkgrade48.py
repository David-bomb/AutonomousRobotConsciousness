"""Восемь команд при первой развилке на учебных заданиях 4 и 5 и штатное продолжение."""
from collections import Counter,defaultdict
import torch
from pathlib import Path
import numpy as np
from service_grade48 import rows,OUT as BASE,SOURCE
from service_orbit46_replay import collect
from service_stuck_profile import degrees
from service_window_profile import observe
from protocol import HERE,course,digest,read
from service_leaf_training import policy
from policy_impl import batch,encode,MOVES

OUT=HERE/"forkgrade48"

def tasks():
    assert read(BASE/"registration.json")["actor"]==digest(SOURCE/"weights.pt")
    part=read(BASE/"course/result.json")
    assert part["registration"]==digest(BASE/"registration.json")
    records={}
    for f,h in part["files"].items():
        assert digest(BASE/"course"/f)==h
        for t in read(BASE/"course"/f):records[t["ride"]["name"]]=t
    cases=[]
    for row in rows("course"):
        if row["stage"]not in (4,5):continue
        assert "train" in row["name"]
        p=records[row["name"]]
        t=p["ride"]
        where=p["sites"]["junction"]
        assert where and where["move"]=="straight" and p["sites"]["view"]is None
        cases.append((row,where["step"],t))
    assert len(cases)==len({r["task_id"]for r,j,t in cases})==340
    return cases

def view(row,j,t):
    e=course.CourseRide(row)
    for c in t["commands"][:j]:assert not e.step(int(c))[1]
    return e.view()

def inspect(row,j,t):
    e=course.CourseRide(row)
    start=None
    last=None
    got=False
    back=later=spotted=None
    for i,c in enumerate(t["commands"]):
        v=e.view()
        if i==j:start=v.position
        if i>=j:
            d=observe(v,int(c))
            if d["visible"]and spotted is None:spotted=i
            if got:
                if v.position==start and back is None:back=i
                if v.position!=start and degrees(v)>=3 and later is None:later=i
            if d["accept"]:got=True
        assert e.step(int(c))[1]==(i+1==t["steps"])
    assert e.record()==t
    return dict(view=spotted,accepted=got,back=back,later=later)

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    cases=tasks()
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),baseline=digest(BASE/"course/result.json"),
        train=digest(HERE/"train-pools.json"),collect=digest(HERE/"service_orbit46_replay.py"),mask=digest(HERE/"service_window_profile.py"),
        design="All 340 original training maps of curriculum stages 4 and 5, native first decision with >=3 allowed public moves and a previous move. Reproduce the original prefix, try all eight actions and continue with the same frozen network. Physical replay of every alternative. Use outcomes and visible windows only. No stage validation. Data collection and diagnostics on CPU."))
    net=policy(actor,"cpu")
    counts=defaultdict(Counter)
    features=[]
    hashes={}
    observations=defaultdict(list)
    for start in range(0,len(cases),10):
        if (HERE/"verified-target.json").exists():return
        path=OUT/f"{start:04d}.json"
        part=cases[start:start+10]
        if not path.exists():course.register(path,collect(net,part))
        hashes[path.name]=digest(path)
        data=read(path)
        for row,j,t in part:
            v=view(row,j,t)
            assert degrees(v)>=3
            a=MOVES.index(v.last_move)
            z=data[row["task_id"]+"-"+str(j)]
            assert z["greedy"]==a==int(t["commands"][j]) and z["rides"][a]==t
            features.append(encode(v))
            side=[]
            for d,rec in enumerate(z["rides"]):
                assert rec["commands"].startswith(t["commands"][:j]+str(d))
                meta=inspect(row,j,rec)
                x,y=MOVES[d].value
                dx,dy=v.last_move.value
                if x*dx+y*dy==0 and not observe(v,d)["hit"]:side.append((d,rec,meta))
            assert len(side)==1
            d,alt,meta=side[0]
            observations[v].append((row["name"],t["success"],alt["success"]))
            for group in ("total","stage"+str(row["stage"]),row["family"]):
                counts[group].update(n=1,actual=t["success"],side_wins=alt["success"],side_qualified=int(alt["qualified"]),
                   any_win=int(any(w["success"]for w in z["rides"])),view=int(meta["view"]is not None),visit=int(meta["accepted"]),
                   return_to_junction=int(meta["back"]is not None),next_junction=int(meta["later"]is not None),
                   attempts=len(z["rides"]),commands=sum(p["steps"]for p in z["rides"]),suffix=sum(p["steps"]-j for p in z["rides"]))
        if start%50==0:print(start,counts["total"],flush=True)
    captured=[]
    hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].clone()))
    q=torch.cat([net(*batch(features[j:j+32],"cpu")) for j in range(0,len(features),32)])
    hook.remove()
    x=torch.cat(captured)
    assert q.argmax(1).tolist()==[int(t["commands"][j]) for r,j,t in cases]
    assert x.shape==(340,627)
    dest=OUT/"features.npz"
    if not dest.exists():
        tmp=OUT/"writing.npz"
        np.savez(tmp,head=x.numpy(),q=q.numpy())
        tmp.replace(dest)
    with np.load(dest,allow_pickle=False)as f:
        assert np.array_equal(f["q"],q.numpy())and np.array_equal(f["head"],x.numpy())
    duplicates=[v for v in observations.values()if len(v)>1]
    conflicts=[v for v in duplicates if len(set((a,b)for name,a,b in v))>1]
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),files=hashes,features=digest(dest),
          counts=counts,unique=len(observations),duplicates=duplicates,conflicts=conflicts))
    print("observations",len(observations),len(duplicates),len(conflicts),flush=True)
    print(dict(counts),flush=True)

if __name__=="__main__":main()
