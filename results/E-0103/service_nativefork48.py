"""Дозаполнить исходы пары «прямо или в сторону» на тройных развилках обычных учебных карт."""
from collections import Counter,defaultdict
import torch
import numpy as np
from pathlib import Path
from service_post48 import rows_of,mask
from service_postcredit48_v2 import load,SOURCE,BANK
from service_near48 import collect
from frontier_data import FOLDER
from protocol import HERE,course,read,digest
from service_leaf_training import policy
from policy_impl import MOVES

OUT=HERE/"nativefork48"

def select(z):
    x=z["head"].numpy()
    prev=x[:,615:619]
    a=z["action"].numpy()
    obs=x[:,552:615].reshape(-1,9,7)
    assert [m.value for m in MOVES[:4]]==[(0,-1),(1,0),(0,1),(-1,0)]
    clear=obs[:,[1,5,7,3],1]<1
    forward=np.argmax(prev,axis=1)
    side=(clear.argmin(1)+2)%4
    ok=(prev.sum(1)>0)&(clear.sum(1)==3)&((forward-side)%2==1)
    take=ok&((a==forward)|(a==side))
    alt=np.where(a==forward,side,forward)
    i=np.where(take)[0]
    assert (z["step"][i]>0).all() and (alt[i]!=a[i]).all() and clear[i,alt[i]].all() and clear[i,a[i]].all()
    known=mask({k:v.numpy()for k,v in z.items()if k in ("q","step","action")})
    has=known[i,alt[i]]
    wanted=np.zeros_like(known)
    wanted[i[~has],alt[i[~has]]]=True
    assert len(i)==5621 and int(has.sum())==2513 and int(wanted.sum())==3108
    return i,forward,side,alt,wanted

def inspect(z,rewards):
    x=z["head"].numpy()
    i,forward,side,alt,wanted=select(z)
    a=z["action"].numpy()
    winners=z["won"].numpy().astype(bool)
    gap=z["q"].numpy().max(1)-z["q"].numpy()[np.arange(len(a)),alt]
    ids=z["index"].numpy()
    local=x[:,552:615].reshape(-1,9,7)
    near=local[:,:,5:].sum((1,2))>0
    enclosed=(local[:,[2,8,6,0],1]==1).all(1)
    out={}
    for name,m in {"all":a>=0,"added":wanted.any(1),"turn":a==forward,"straight":a==side,
                   "no_view":~near,"visible":near,"enclosed":enclosed,"narrow":gap<=.1,"wide":gap>.5}.items():
        v=i[m[i]]
        ok=rewards[v,alt[v]]>0
        win=winners[v]
        new=v[ok&~win]
        loss=v[~ok&win]
        out[name]=dict(sites=len(v),parents=len(set(ids[v])),rescue=len(new),rescued=len(set(ids[new])),
            lose=len(loss),lost=len(set(ids[loss])),both=int((win&ok).sum()),neither=int((~win&~ok).sum()))
    return out

def verified():
    z,(a,b,r)=load()
    rec=read(OUT/"result.json")
    assert rec["registration"]==digest(OUT/"registration.json")and rec["returns"]==digest(OUT/"returns.npy")
    assert read(OUT/"registration.json")["source"]==digest(BANK/"0/result.json")
    for f,h in rec["files"].items():assert digest(OUT/f)==h
    new=np.load(OUT/"returns.npy",allow_pickle=False)
    i,fw,side,alt,wanted=select(z)
    assert np.array_equal(new[~wanted],r.numpy()[~wanted])
    assert inspect(z,new)==rec["groups"]
    return z,(a,b,torch.from_numpy(new)),i,alt

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),source=digest(BANK/"0/result.json"),
        train=digest(FOLDER/"train.json"),collect=digest(HERE/"service_near48.py"),helper=digest(HERE/"teacher_fork_probe.py"),
        grade=digest(HERE/"gradebank48/result.json"),
        design="Training maps only. After an axial command with three open axial neighbors, forward available and one perpendicular side open, compare the two if the actor chose either. Diagonals and reverse remain available to the policy. Reuse earlier measured returns, run every missing alternative physically before first repeated public state. Restore original policy immediately after the alternative, verify every positive tape from the start. CPU diagnostic."))
    z,(a,b,r)=load()
    i,fw,side,alt,wanted=select(z)
    rewards=r.numpy().copy()
    native,rows,tapes,_=rows_of(0)
    net=policy(actor,"cpu")
    counts=Counter()
    files={}
    for j,(row,t)in enumerate(zip(rows,tapes,strict=True)):
        if (HERE/"verified-target.json").exists():return
        idx=np.where(z["index"].numpy()==j)[0]
        if not wanted[idx].any():continue
        f=OUT/f"{j:04d}.json"
        if not f.exists():
            rec=collect(net,row,t,z["step"].numpy()[idx],wanted[idx])
            course.register(f,dict(parent=row["task_id"],trials=rec))
        obj=read(f)
        assert obj["parent"]==row["task_id"]
        files[f.name]=digest(f)
        assert [p[:2]for p in obj["trials"]]==np.argwhere(wanted[idx]).tolist()
        for step,d,rec in obj["trials"]:
            assert rec["commands"].startswith(t["commands"][:step]+str(d))and rec["name"]==row["name"]
            assert (rec["success"]and .85<=rec["actual_return"]<=1.)or(not rec["success"]and rec["actual_return"]==0.)
            if rec["success"]:
                e=course.CourseRide(row)
                for k,c in enumerate(rec["commands"]):assert e.step(int(c))[1]==(k+1==rec["steps"])
                assert e.record()==rec
            rewards[idx[step],d]=rec["actual_return"]
            counts.update(tries=1,won=rec["success"],commands=rec["steps"],suffix=rec["steps"]-step)
        if j%50==0:print(j,counts,flush=True)
    assert counts["tries"]==3108
    path=OUT/"returns.npy"
    if not path.exists():
        tmp=OUT/"pending.npy"
        np.save(tmp,rewards)
        tmp.replace(path)
    assert np.array_equal(np.load(path,allow_pickle=False),rewards)
    groups=inspect(z,rewards)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),counts=counts,files=files,
          groups=groups,returns=digest(path)))
    print(counts,groups,flush=True)

if __name__=="__main__":main()
