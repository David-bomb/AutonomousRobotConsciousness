"""Оценки одной сети на одном пройденном пути при восьми симметриях train."""
from pathlib import Path
from collections import Counter
import torch
import numpy as np
from protocol import HERE,course,digest,read
from service_postcredit48_v2 import data_of,BANK,SOURCE
from service_post48 import rows_of,mask
from service_leaf_training import policy
from frontier_data import FOLDER
from policy_impl import batch,encode
from rotation_probe import transformed,action_map

OUT=HERE/"vote48"
CLASSES=[(g,m) for m in (False,True) for g in range(4)]
ACTIONS=[action_map(g,m) for g,m in CLASSES]

def covariant(grid,g,m):
    return np.rot90(np.fliplr(grid) if m else grid,-g)

def observations(row,tape,n,g,m):
    other=transformed(row,g,m)
    sim=course.CourseRide(other)
    perm=action_map(g,m)
    xs=[]
    for j in range(n):
        xs.append(encode(sim.view()))
        assert sim.step(perm[int(tape["commands"][j])])[1]==(j+1==tape["steps"])
    if n==tape["steps"]:
        record=sim.record()
        for key in ("status","actual_return","bumps","steps","refuels","repairs","success"):
            assert record[key]==tape[key]
    return xs

def compare(left,right,g,m):
    assert len(left)==len(right)
    perm=action_map(g,m)
    for k in set((0,len(left)//2,len(left)-1)):
        (raw,geo,vec),(rot,aux,d)=left[k],right[k]
        assert np.array_equal(rot,covariant(raw,g,m))
        x,y,b,c,w,h=geo
        if m:x,b=w-1-x,w-1-b
        for _ in range(g):
            x,y,b,c,w,h=h-1-y,x,h-1-c,b,h,w
        assert aux==(x,y,b,c,w,h)
        assert np.array_equal(vec[4:8],d[4:8])
        assert np.array_equal(covariant(vec[8:71].reshape(3,3,7),g,m),d[8:71].reshape(3,3,7))
        assert np.array_equal(vec[71:79],d[71:79][perm])
        assert np.array_equal(vec[79:],d[79:])

def collect(net,z,rows,tapes,start):
    records=[]
    where=torch.where((z["index"]>=start)&(z["index"]<start+20))[0]
    for i in range(start,start+20):
        n=int((z["index"]==i).sum())
        assert n>0
        variants=[]
        for g,m in CLASSES:
            inp=observations(rows[i],tapes[i],n,g,m)
            variants.append(inp)
            compare(variants[0],inp,g,m)
        records.extend(zip(*variants,strict=True))
    assert len(records)==len(where)
    all_scores=[]
    for w,key in enumerate(ACTIONS):
        inputs=[vec[w] for vec in records]
        pred=torch.cat([net(*batch(inputs[j:j+32],"cpu")) for j in range(0,len(inputs),32)])
        all_scores.append(pred[:,key])
    output=torch.stack(all_scores,1)
    assert torch.allclose(output[:,0],z["q"][where],atol=2.e-5,rtol=0.)
    assert torch.equal(output[:,0].argmax(1),z["action"][where])
    return output.numpy()

def merged():
    files={}
    parts=[]
    for i in range(0,960,20):
        f=OUT/f"{i:04d}.npz"
        files[f.name]=digest(f)
        with np.load(f,allow_pickle=False)as data:parts.append(data["logits"])
    logits=torch.from_numpy(np.concatenate(parts))
    assert logits.shape==(42941,8,8)and torch.isfinite(logits).all()
    return logits,files

def verified():
    receipt=read(OUT/"result.json")
    assert receipt["registration"]==digest(OUT/"registration.json")
    reg=read(OUT/"registration.json")
    assert reg["actor"]==digest(SOURCE/"weights.pt") and reg["code"]==digest(Path(__file__))
    assert reg["source"]==digest(BANK/"0/result.json")
    logits,files=merged()
    assert files==receipt["files"]
    return logits

def metrics(z,r,actions,allowed):
    idx=z["index"]
    previous=z["action"]
    amount=len(idx)
    first=torch.full((960,),amount,dtype=torch.long)
    first.scatter_reduce_(0,idx,torch.where(actions!=previous,torch.arange(amount),amount),reduce="amin")
    changed=first<amount
    rows=first[changed]
    orig=z["won"][rows]>0
    choice=actions[rows]
    known=allowed[rows,choice]
    after=r[rows,choice]>0
    saved=((~orig)&after).sum()
    lost=(orig&known&~after).sum()
    assert not (after&~known).any()
    return dict(changed=int(changed.sum()),covered=int(known.sum()),unknown=int((~known).sum()),
        saved=int(saved),lost=int(lost),uncertain_won=int((orig&~known).sum()),uncertain_lost=int((~orig&~known).sum()),
        changed_first=int((z["step"][rows]==0).sum()),bound=[373+int(saved-lost-(orig&~known).sum()),373+int(saved-lost+(~orig&~known).sum())])

def details(z,r,q):
    allowed=torch.from_numpy(mask({k:v.numpy()for k,v in z.items()}))
    assert allowed.sum()==53221
    actions=z["action"]
    results={}
    for count in (4,8):
        scores=q[:,:count,:]
        avg=scores.mean(1)
        votes=torch.nn.functional.one_hot(scores.argmax(2),8).sum(1)
        assert (votes.sum(1)==count).all()
        choices={}
        for share in (.05,.1,.2,.4,.6,.8,1.):
            choices["mean"+str(share)]=((1.-share)*q[:,0]+share*avg).argmax(1)
        for t in range(count//2+1,count):
            n,index=votes.max(1)
            choices["majority"+str(t)]=torch.where(n>=t,index,actions)
        results[str(count)]={key:metrics(z,r,act,allowed) for key,act in choices.items()}
    return results

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    z,(a,b,r),_=data_of(0)
    native,rows,tapes,_=rows_of(0)
    assert native==rows and len(rows)==960
    assert len(z["index"])==42941 and len(set(tuple(a)for a in ACTIONS))==8
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        source=digest(BANK/"0/result.json"),transform=digest(HERE/"rotation_probe.py"),base=digest(HERE/"service_postcredit48_v2.py"),
        actions=ACTIONS,classes=CLASSES,
        design="Frozen CPU only. Replay the same actual command prefix in eight transformed training environments. Store logits mapped back to the original physical directions. Assess the earliest deviation proposed by mixing original and averaged scores or imposing a vote threshold. Distinguish previously measured continuations from unknown, bound their effects. No training or assessment inputs."))
    net=policy(actor,"cpu")
    for start in range(0,960,20):
        if (HERE/"verified-target.json").exists():return
        file=OUT/f"{start:04d}.npz"
        if not file.exists():
            data=collect(net,z,rows,tapes,start)
            temp=file.with_name(file.stem+"-tmp.npz")
            np.savez(temp,logits=data)
            temp.replace(file)
        if start%100==0:print("parents",start+20,flush=True)
    q,files=merged()
    assert torch.allclose(q[:,0],z["q"],atol=2.e-5,rtol=0.)
    results=details(z,r,q)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),files=files,
        views=len(q),scored=len(q)*len(CLASSES),details=results,
        limits="First changed command only. Bounds refer to continuation by the old policy. Neither multiple changes nor deploying an ensemble measured here."))
    assert torch.equal(q,verified())
    print(results,flush=True)
if __name__=="__main__":main()
