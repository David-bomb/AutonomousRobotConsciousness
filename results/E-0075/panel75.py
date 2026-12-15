"""Common T01 witness views with a true physical shortest-first-step scoring oracle."""
import argparse
from collections import Counter
import multiprocessing as mp
import time
from data75 import HERE,RUNS,WIT,bank,begin,env_for,panels,read,record,rows,setup,wave,write
from actor75 import BlindView,MOVES,Policy,fresh,np

def measured(task):
    r,path,variants=task
    actors={label:Policy(fresh(),arm,k) for label,arm,k in variants}
    env=env_for(r);w=len(r["grid"][0]);roads={(x,y) for y,row in enumerate(r["grid"]) for x,c in enumerate(row) if c!="#"}
    rec=dict(name=r["name"],family=r["family"],views=[]);commands=[]
    for depth in (.15,.40,.65):
        stop=min(len(path)-2,int(depth*(len(path)-1)))
        while env.steps<stop:
            x,y=env.position;nx,ny=path[env.steps+1]
            a=next(i for i,m in enumerate(MOVES) if m.value==(nx-x,ny-y))
            env.step(MOVES[a]);commands.append(str(a))
            if env.position!=(nx,ny):raise AssertionError("Invalid training witness")
        v=BlindView.observe(env.view);obs=dict(step=env.steps,depth=depth,pos=v.position,readings=[v.fuel_distance,v.repair_distance])
        target=None
        for label,_,k in variants:
            start=time.perf_counter();x,b,t,d=actors[label].encode(v);full=time.perf_counter()-start
            if target is None:
                target=t;ds={p:z for p,z,_ in wave(env.level.grid,[(t%w,t//w)])};px,py=v.position
                correct=[i for i,m in enumerate(MOVES) if ds.get((px+m.value[0],py+m.value[1]))==ds[v.position]-1
                         and (not all(m.value) or ((px+m.value[0],py) in roads and (px,py+m.value[1]) in roads))]
                obs.update(target=t,correct=correct)
            assert target==t
            prop=x[:,1] if x[:,4].any() else x[:,0]
            obs[label]=dict(**d,K=k,full_seconds=full,top=int(prop.argmax()),accuracy=int(int(prop.argmax()) in correct),
                mass=float(prop[correct].sum()),mixture_mass=float(np.exp(b[correct]).sum()),proposal=prop.tolist())
        assert len({obs[l]["eligible"] for l,_,k in variants})==1
        rec["views"].append(obs)
    rec["witness_commands"]="".join(commands);return rec

def summary(vs,variants):
    if not vs:return dict(n=0)
    out={"n":len(vs)}
    for label,_,_ in variants:
        rr=[v[label] for v in vs]
        out[label]={k:float(np.mean([r.get(k,0) for r in rr])) for k in ("mass","mixture_mass","positive","ess","accuracy","seconds","full_seconds")}
        out[label].update(zeros=sum(r.get("positive",0)==0 for r in rr),reasons=dict(Counter(r["reason"] for r in rr)),
                   searches=dict(Counter(r.get("search","none") for r in rr)))
    out["delta_P_R8"]={k:out["P8"][k]-out["R8"][k] for k in ("mass","positive","ess","accuracy")}
    return out

def main(tag):
    out=begin(tag);pilot=tag=="DP01p"
    p,t=panels(bank("fit"));rr=p if pilot else t
    ks=[8,16,32] if pilot else sorted({8,read(RUNS/"DP01p/result.json")["time_K"]})
    variants=[(f"R{k}","R",k) for k in ks]+[("P8","P",8)]
    names={r["name"] for r in rr};witness={r["name"]:r["path"] for r in rows(WIT,names)}
    assert len(witness)==len(names)==(12 if pilot else 64)
    vs=[]
    with mp.get_context("spawn").Pool(2,initializer=setup) as pool:
        for rec in pool.imap(measured,[(r,witness[r["name"]],variants) for r in rr]):
            record(out/"maps.jsonl",rec);vs.extend(rec["views"])
    eligible=[v for v in vs if v["P8"]["eligible"]]
    result=dict(all=summary(vs,variants),eligible=summary(eligible,variants),
         full_path_search=summary([v for v in eligible if v["P8"]["search"]=="complete"],variants))
    if pilot:
        target=sum(v["P8"]["seconds"] for v in eligible)
        times={k:sum(v[f"R{k}"]["seconds"] for v in eligible) for k in ks}
        result.update(time_K=min(ks,key=lambda k:abs(times[k]-target)) if eligible else 8,timing=dict(P=target,R=times))
    else:result["time_K"]=read(RUNS/"DP01p/result.json")["time_K"]
    write(out/"result.json",result);print(tag,"K",result["time_K"],"eligible",result["eligible"])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("DP01p","DP01t"));main(p.parse_args().tag)
