"""Аудит полного совпадения публичных наблюдений в самостоятельных поездках train."""
from pathlib import Path
from collections import defaultdict, Counter
import torch
from protocol import HERE,digest,course,read
from service_post48 import rows_of,mask
from service_postcredit48_v2 import data_of,BANK,SOURCE
from frontier_data import FOLDER
OUT=HERE/"cycle48"

def select(v,idx):
    return int(bool(v[idx].any()))

def main():
    torch.set_num_threads(1)
    actor=SOURCE/"weights.pt"
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(actor)
    z,(a,b,r),_=data_of(0)
    native,rows,tapes,_=rows_of(0)
    assert native==rows and len(rows)==960
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),actor=digest(actor),train=digest(FOLDER/"train.json"),
        source=digest(BANK/"0/result.json"),post=digest(HERE/"service_postcredit48_v2.py"),
        design="Only actual phase 144 trajectories on native training data. First identical complete public observation and first onset. Verify exact periodic commands and all simulated outcomes until termination. Count positive measured single substitutions before and during the first cycle. Identify unresolved alternatives, near stations and close logits. No parameter updates."))
    count=defaultdict(Counter)
    details=[]
    pos=0
    check=torch.from_numpy(mask({k:v.numpy()for k,v in z.items()}))
    near=z["head"][:,552:615].reshape(-1,9,7)[:,:,5:].sum((1,2))>0
    gap=z["q"].max(1,keepdim=True).values-z["q"]
    allowed=(r>0)&check
    resc=allowed.any(1)
    narrow=(allowed&(gap<=.1)).any(1)
    for i,(row,t) in enumerate(zip(rows,tapes,strict=True)):
        if (HERE/"verified-target.json").exists():return
        n=int((z["index"]==i).sum())
        assert torch.equal(z["step"][pos:pos+n],torch.arange(n))
        sim=course.CourseRide(row)
        seen={}
        obs=[]
        cmd=t["commands"]
        first=None
        period=None
        hits=[]
        for j,c in enumerate(cmd):
            view=sim.view()
            if j<n:
                assert view not in seen and int(c)==a[pos+j]
                seen[view]=j
                obs.append(view)
                if view.moved is False:hits.append(j)
            else:
                if j==n:
                    first=seen[view]
                    period=n-first
                    assert not t["success"] and period>=1
                src=first+(j-first)%period
                assert view==obs[src] and cmd[src]==c
            assert sim.step(int(c))[1]==(j+1==t["steps"])
        assert sim.record()==t
        assert (first is not None)==(t["steps"]>n)
        match=(first is not None)
        stop=first if match else n
        before=slice(pos,pos+stop)
        inside=slice(pos+stop,pos+n)
        all_=slice(pos,pos+n)
        fixed=not t["success"] and select(resc,all_)
        a1=int(fixed and select(resc,before))
        a2=int(fixed and select(resc,inside))
        relaxed=int(fixed and select(narrow,inside))
        assert bool(fixed)==bool(a1 or a2)
        kinds=[t["status"],row["family"],"total"]
        if not t["success"]:kinds.append("failed")
        if match:
            name="p1"if period==1 else("p2"if period==2 else("p3to8"if period<=8 else "plong"))
            kinds.extend(("cycle",name,t["status"]+"_cycle"))
        elif not t["success"]:kinds.append("no_cycle")
        ct=Counter(maps=1,won=int(t["success"]),repeats=int(match),extra=t["steps"]-n,steps=t["steps"],observed=n,
            check=int(check[all_].sum()),untested=7*n-int(check[all_].sum()),cycle_choices=int(check[inside].sum()),
            near=select(near,inside),had_bump=int(t["bumps"]>0),in_cycle_bump=int(any(s>=stop for s in hits)),
            rescue=int(fixed),earlier=a1,within=a2,only_earlier=int(a1 and not a2),only_within=int(a2 and not a1),
            first_in_cycle=int(match and resc[pos+stop]),close_within=relaxed,close_any=int(fixed and select(narrow,all_)),
            near_rescue=int(fixed and select(near&resc,inside)))
        for key in kinds:count[key].update(ct)
        details.append(dict(index=i,task_id=row["task_id"],status=t["status"],onset=first,period=period,first_repeat=n if match else None,values=ct))
        pos+=n
    assert pos==42941 and count["total"]["check"]==53221 and count["failed"]["maps"]==587
    assert count["failed"]["rescue"]==248 and count["failed"]["close_any"]==91
    course.register(OUT/"parents.json",details)
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),records=digest(OUT/"parents.json"),counts=count,
        meaning="One observation includes the entire accumulated map, position, previous action and its outcome. Periodicity verified on the actual recorded suffix, no extrapolation after termination. Earlier and within may both be true. Unknown alternatives do not count as failures."))
    print({k:dict(count[k]) for k in ("cycle","no_cycle")},flush=True)
if __name__=="__main__":main()
