"""Paired scoring on witness prefixes. Hidden maps are accessed only by the evaluator."""
from collections import Counter
import multiprocessing as mp
import time
from data88 import WIT,begin,env_for,record,rows,setup,splits,wave,write
from actor88 import BlindView,MOVES,Policy,fresh,np,observations
from maze.grid import destination

def measured(job):
    row,path=job;actors={a:Policy(fresh(),a) for a in "IJ"}
    env=env_for(row);grid=env.level.grid
    truth=np.array([[c!="#" for c in line] for line in grid],bool);h,w=truth.shape
    rec=dict(name=row["name"],family=row["family"],views=[]);commands=[]
    for depth in (.15,.55):
        stop=min(len(path)-2,int(depth*(len(path)-1)))
        while env.steps<stop:
            x,y=env.position;nx,ny=path[env.steps+1]
            a=next(i for i,m in enumerate(MOVES) if m.value==(nx-x,ny-y))
            env.step(MOVES[a]);commands.append(str(a));assert env.position==(nx,ny)
        v=BlindView.observe(env.view);obs,sites,pos,goal=observations(v)
        dist={pt:s for pt,s,_ in wave(grid,[v.position])};out=dict(depth=depth,step=env.steps,pos=pos,readings=[v.fuel_distance,v.repair_distance])
        for arm,actor in actors.items():
            tic=time.perf_counter();x,b,t,d=actor.encode(v);seconds=time.perf_counter()-tic
            if arm=="I":
                back={pt:s for pt,s,_ in wave(grid,[(t%w,t//w)])}
                correct=[i for i,m in enumerate(MOVES) if back.get(destination(grid,v.position,m))==back[v.position]-1]
                out.update(target=t,correct=correct,at_target=int(pos==t),g05=d["g"])
            else:assert t==out["target"]
            m=x[:,1].astype(float) if d["n"] else np.eye(8)[d["g"]];mix=np.exp(b)
            d=dict(d);d["evidence_mass"]=d.pop("mass",None)
            r=dict(**d,mass=float(m[correct].sum()),top=int(m.argmax()),accuracy=int(m.argmax() in correct),
                mix_mass=float(mix[correct].sum()),mix_top=int(b.argmax()),changed=int(b.argmax()!=d["g"]),seconds=seconds,
                brier=None,ambiguity=None,lengths=[],proposal=m.tolist())
            _,arr,ds,_,_=actor.snapshot(v,t)
            if arr is not None and len(arr):
                unknown=obs==0;p=arr.mean(0)
                if unknown.any():
                    r.update(brier=float(((p[unknown]-truth[unknown])**2).mean()),ambiguity=float((p[unknown]*(1-p[unknown])).mean()))
                for dest in sorted({goal,*[int(j) for group in sites for j in group]}):
                    actual=dist[(dest%w,dest//w)];est=float(ds[:,dest].mean())
                    r["lengths"].append(dict(target=dest,actual=actual,predicted=est,error=abs(actual-est)))
            out[arm]=r
        rec["views"].append(out)
    rec["witness_commands"]="".join(commands);return rec

def summary(vs):
    total={"views":len(vs),"first_tasks":sum(not v["at_target"] for v in vs)}
    for arm in "IJ":
        rr=[v[arm] for v in vs];first=[v[arm] for v in vs if not v["at_target"]]
        def avg(seq):return float(np.mean(seq)) if seq else None
        r={k:avg([x[k] for x in first]) for k in ("mass","accuracy","mix_mass","changed")}
        for k in ("brier","ambiguity","seconds","distinct","n","sensor","connected","drawn"):
            r[k]=avg([x[k] for x in rr if x.get(k) is not None])
        r.update(reasons=dict(Counter(x["reason"] for x in rr)),brier_views=sum(x["brier"] is not None for x in rr),
                 length_mae=avg([p["error"] for x in rr for p in x["lengths"]]),length_count=sum(len(x["lengths"]) for x in rr))
        total[arm]=r
    return total
def main():
    out=begin("RG01b");rr=splits()["D"];routes={r["name"]:r["path"] for r in rows(WIT,{r["name"] for r in rr})}
    assert len(routes)==len(rr);records=[]
    with mp.get_context("spawn").Pool(2,initializer=setup) as pool:
        for rec in pool.imap(measured,[(r,routes[r["name"]]) for r in rr]):
            record(out/"maps.jsonl",rec);records.append(rec)
    groups=sorted({r["family"] for r in rr})+["others","all"]
    results={g:summary([v for rec in records if g=="all" or g==rec["family"] or (g=="others" and rec["family"]!="rings") for v in rec["views"]]) for g in groups}
    write(out/"result.json",results);print("RG01",results["rings"],flush=True)
if __name__=="__main__":main()


