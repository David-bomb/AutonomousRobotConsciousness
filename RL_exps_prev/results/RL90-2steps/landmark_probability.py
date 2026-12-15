"""Compare likelihood-weighted reset action forecasts to the same worlds weighted equally."""
import argparse
from collections import Counter
import ctypes as ct
from functools import lru_cache
import json
import numpy as np
from landmark_probability_pilot import inputs,Board,env_for,evidence,draw,descriptor
from prepare_wave3 import HERE,SURVEY,encode,put,digest


@lru_cache(1)
def kernel():
    d=ct.CDLL(str(SURVEY/"landmark_likelihood.dll"))
    array=np.ctypeslib.ndpointer(np.float64,flags="C_CONTIGUOUS")
    d.landmark_probability.argtypes=[ct.c_char_p]+[ct.c_int]*5+[array]
    d.landmark_reached.argtypes=[array,ct.c_int,ct.c_int,ct.c_int];d.landmark_reached.restype=ct.c_double
    return d


def likelihood(flat,w,h,p,f,hp):
    out=np.zeros(16)
    assert kernel().landmark_probability(flat,w,h,p,f,hp,out)==1
    return out


def run(i):
    directory=SURVEY/"landmark-weighted-reset";directory.mkdir(exist_ok=True)
    path=directory/f"{i:05}.json"
    if path.exists():return
    raw,dll=inputs();row=json.loads(raw[i])
    pilot=json.loads((SURVEY/"landmark-probability-pilot"/f"{i:05}.json").read_bytes())
    v=env_for(row).view;args=evidence(v,(None,None));mem,w,h,p,_,goal,fd,rd,_,_,fuel,hp=args
    real="".join(row["grid"]).replace("A",".").encode()
    actual=likelihood(real,w,h,p,fuel,hp);assert actual[8:12].sum()==pilot["true_witnesses"] and actual[12:].sum()>0
    # For evaluation the actual map is used only here and never enters the proposal weights.
    b=Board(row);truth=[int(b.lengths["F"][q]<fd) if q!=p else -1 for q in b.table[p]]
    _,_,true_good=descriptor(real,args)
    estimates=[]
    maps,_=draw(args,32);j=0
    for flat,style in maps:
        witness=dll.origin_test(mem,flat,w,h,p,goal,fuel,hp,p,0)
        if not witness:continue
        a=likelihood(flat,w,h,p,fuel,hp);old=pilot["compatible"][j];j+=1
        assert old["style"]==style and witness==old["witnesses"]==a[8:12].sum() and a[12:].sum()>0
        estimates.append(dict(likelihood=a.tolist(),gradient=old["gradient"],good=old["good"]))
    assert j==len(pilot["compatible"])
    put(path,encode(dict(index=i,geometry=row["geometry"],own=pilot["own"],legal=pilot["legal"],true_gradient=truth,
                         true_good=true_good[0].tolist(),actual_likelihood=actual.tolist(),proposals=estimates)))


def summarize():
    files=[];stats={};support=Counter()
    for i in range(4000,4600):
        path=SURVEY/"landmark-weighted-reset"/f"{i:05}.json";files.append(path);r=json.loads(path.read_bytes())
        obs=r["proposals"]
        if not obs:continue
        legal=np.array(r["legal"]);own=r["own"];support.update(maps=1,multiple=int(len(obs)>=2))
        a=np.array([q["likelihood"] for q in obs]);w=a[:,12:].sum(1)
        for target in ("gradient","good"):
            votes=np.array([q[target] for q in obs]);truth=np.array(r["true_"+target])
            for name,weights in (("uniform",np.ones(len(obs))),("assignments",a[:,8:12].sum(1)),("sqrt",np.sqrt(w)),("exact",w)):
                scores=np.average(votes,axis=0,weights=weights);q=np.where(legal,scores,-2)
                best=int(q.argmax());chosen=best if q[best]>q[own]+.10 else own
                s=stats.setdefault(target+"-"+name,Counter())
                s.update(sse=float(((scores[legal]-truth[legal])**2).sum()),legal=int(legal.sum()),
                         edits=int(chosen!=own),up=int(truth[chosen]>truth[own]),down=int(truth[chosen]<truth[own]))
    for s in stats.values():s["brier"]=s["sse"]/s["legal"]
    from pack_selection_runs import archive
    archive("landmark-weighted-reset",files)
    put(SURVEY/"landmark-weighted-reset.json",encode(dict(maps=600,support=support,scores=stats,
        source=digest(SURVEY/"landmark-probability-reset.json"),kernel=digest(SURVEY/"landmark_likelihood.dll"),
        archive=digest(HERE/"landmark-weighted-reset.zip"),audit=digest(SURVEY/"landmark-probability-audit.json"))))
    print(support,stats,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=2);p.add_argument("--summarize",action="store_true");args=p.parse_args()
    assert json.loads((SURVEY/"landmark-probability-reset.json").read_bytes())["proceed"]
    from concurrent.futures import ProcessPoolExecutor
    if not args.summarize:
        with ProcessPoolExecutor(args.workers) as pool:
            for j,_ in enumerate(pool.map(run,range(4000,4600),chunksize=4)):
                if j%200==199:print(j+1,flush=True)
    summarize()
