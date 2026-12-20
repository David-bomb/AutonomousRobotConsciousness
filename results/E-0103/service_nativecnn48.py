"""Восстановить штатную память до первого повтора в двух ориентациях native train."""
from pathlib import Path
from collections import Counter
import torch
import numpy as np
from protocol import HERE,digest,course,read
from service_post48 import rows_of,mask
from service_postcredit48_v2 import data_of,BANK,SOURCE
from service_leaf_training import policy,inputs
from frontier_data import FOLDER
from policy_impl import batch,encode,SYMBOLS
from repeated_ride_training import PackedGrids

OUT=HERE/"nativecnn48"
KEYS=("packed","geometry","local","won","q","r","action","index","step","known")
def build(g,z,r,rows,tapes,start):
    observations=[]
    use=(z["index"]>=start)&(z["index"]<start+20)
    n=int(use.sum())
    for i in range(start,start+20):
        row,tape=rows[i],tapes[i]
        sim=course.CourseRide(row)
        seen=set()
        for j,c in enumerate(tape["commands"]):
            obs=sim.view()
            if obs in seen:
                assert not tape["success"]
                break
            seen.add(obs)
            observations.append(encode(obs))
            assert sim.step(int(c))[1]==(j+1==tape["steps"])
    assert len(observations)==n and n>0
    grid,geo,vec=(t.numpy()for t in batch(observations,"cpu"))
    assert grid.max()<=7 and grid.dtype==np.uint8
    packed=grid[:,:,::2]|(grid[:,:,1::2]<<4)
    assert np.array_equal(grid,PackedGrids(packed)[np.arange(n)])
    data={k:z[k][use].numpy()for k in ("q","action","index","won","step")}
    assert np.array_equal(vec,z["head"][use,544:].numpy())
    return dict(packed=packed,geometry=geo,local=vec,r=r[use].numpy(),known=mask(data),**data)

def load(g):
    root=OUT/str(g)
    reg=read(root/"registration.json")
    receipt=read(root/"result.json")
    assert receipt["registration"]==digest(root/"registration.json")and reg["driver"]==digest(Path(__file__))
    assert reg["actor"]==digest(SOURCE/"weights.pt")and reg["source"]==digest(BANK/str(g)/"result.json")
    n=receipt["counts"]["views"]
    arrays={}
    idx=0
    for start in range(0,960,20):
        f=root/f"{start:04d}.npz"
        assert receipt["files"][f.name]==digest(f)
        with np.load(f,allow_pickle=False)as data:
            assert set(data.files)==set(KEYS)
            end=idx+len(data["q"])
            for name in KEYS:
                v=data[name]
                if name not in arrays:arrays[name]=np.empty((n,*v.shape[1:]),dtype=v.dtype)
                arrays[name][idx:end]=v
        idx=end
    assert idx==n and np.array_equal(arrays["index"][arrays["step"]==0],np.arange(960))
    assert np.array_equal(arrays["q"].argmax(1),arrays["action"])
    assert np.array_equal(mask(arrays),arrays["known"])
    arrays["grids"]=PackedGrids(arrays.pop("packed"))
    return arrays

@torch.inference_mode()
def compile_views(g):
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    assert SYMBOLS[0]=="?" and SYMBOLS[2]=="."
    z,(a,b,r),_=data_of(g)
    native,rows,tapes,_=rows_of(g)
    root=OUT/str(g)
    assert len(native)==len(rows)==960 and all("train"in row["name"]for row in rows)
    course.register(root/"registration.json",dict(driver=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        source=digest(BANK/str(g)/"result.json"),g=g,post=digest(HERE/"service_postcredit48_v2.py"),learner=digest(HERE/"service_leaf_training.py"),
        packed=digest(HERE/"repeated_ride_training.py"),encoder=digest(HERE.parent/"E-0094/policy_impl.py"),
        design="Only states observed by the same frozen navigator on 960 native training tasks, in each orientation separately. Replay exact command prefixes up to the first full repeated view. Validate packed tensors, geometric canvas, actor logits, commands and reward coverage. No training or evaluation data."))
    net=policy(actor,"cpu")
    counts=Counter()
    hashes={}
    maxerr=0.
    cursor=0
    for start in range(0,960,20):
        if (HERE/"verified-target.json").exists():return
        file=root/f"{start:04d}.npz"
        if not file.exists():
            examples=build(g,z,r,rows,tapes,start)
            temp=file.with_name(file.stem+"-tmp.npz")
            np.savez(temp,**examples)
            temp.replace(file)
        with np.load(file,allow_pickle=False)as data:raw={k:data[k]for k in data.files}
        hashes[file.name]=digest(file)
        assert set(raw)==set(KEYS)
        raw["grids"]=PackedGrids(raw.pop("packed"))
        n=len(raw["q"])
        assert torch.equal(z["q"][cursor:cursor+n],torch.from_numpy(raw["q"]))
        assert np.array_equal(raw["r"],r[cursor:cursor+n].numpy())
        assert np.array_equal(mask(raw),raw["known"])
        cursor+=n
        for first in range(0,n,32):
            idx=np.arange(first,min(first+32,n))
            X=inputs(raw,idx,"cpu")
            grid,geo=X[:2]
            w,h=geo[:,4],geo[:,5]
            canvas=(torch.arange(64)[None,None,:]<w[:,None,None])&(torch.arange(64)[None,:,None]<h[:,None,None])
            assert torch.equal(grid!=0,canvas)
            ans=net(*X)
            expected=torch.from_numpy(raw["q"][idx])
            assert torch.allclose(ans,expected,rtol=0.,atol=2.e-5)and torch.equal(ans.argmax(1),expected.argmax(1))
            maxerr=max(maxerr,float((ans-expected).abs().max()))
            counts.update(empty=int((grid==0).sum()),unseen=int((grid==1).sum()),floor=int((grid==3).sum()))
        gap=raw["q"].max(1,keepdims=True)-raw["q"]
        valid=(gap<=.5)&raw["known"]
        pos=(raw["won"][:,None]==0)&(raw["r"]>0)&valid
        neg=(raw["won"][:,None]>0)&(raw["r"]==0)&valid
        counts.update(views=n,success_actions=int(raw["won"].sum()),rescues=int(pos.sum()),losses=int(neg.sum()),
            affected=len(set(raw["index"][pos.any(1)])),protected=len(set(raw["index"][neg.any(1)])))
        if start%200==0:print("orientation",g,start+20,dict(counts),flush=True)
    assert cursor==len(z["q"])and counts["unseen"]>0 and counts["empty"]>0 and counts["floor"]>0
    course.register(root/"result.json",dict(registration=digest(root/"registration.json"),files=hashes,counts=counts,max_error=maxerr))
    view=load(g)
    assert np.array_equal(view["q"],z["q"].numpy())
    print(g,counts,maxerr,flush=True)

if __name__=="__main__":
    for g in (0,1):
        if (HERE/"verified-target.json").exists():break
        compile_views(g)
