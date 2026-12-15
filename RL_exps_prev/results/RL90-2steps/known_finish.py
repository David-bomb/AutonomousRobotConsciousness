"""Group identical revealed road graphs and ask the exact service solver about both possible phases."""
import argparse
from collections import Counter
import ctypes as ct
from functools import lru_cache
import json
import numpy as np
from audit_fuel_gradient import Board,Trip
from closed_branch_pilot import source
from prepare_wave3 import HERE,SURVEY,encode,put,digest


@lru_cache(1)
def solver():
    d=ct.CDLL(str(SURVEY/"station_capacity.dll"))
    ints=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    d.station_capacity.argtypes=[ct.c_char_p,ct.c_int,ct.c_int,ints,ints,ct.c_int,ct.c_int,np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")]
    return d


def collect(i):
    folder=SURVEY/"known-finish";folder.mkdir(exist_ok=True);path=folder/f"{i:05}.json"
    if path.exists():return
    row=json.loads(source()[i]);r=json.loads((SURVEY/"late-opportunity-data"/f"{i:05}.json").read_bytes())
    assert row["geometry"]==r["geometry"]
    b=Board(row);trip=Trip(b);actions=bytes.fromhex(r["base"]["actions"]);groups={}
    for t,a in enumerate(actions):
        trip.snapshot();raw=bytes(trip.memory);groups.setdefault(raw,[]).append((t,trip.p,trip.f,trip.h,a))
        trip.step(a)
    assert trip.status==r["base"]["outcome"]
    summary=Counter();first={};last={};points=np.array([*b.points["F"],*b.points["R"],b.goal],np.int32)
    for raw,logs in groups.items():
        observed=bytearray(raw);observed[b.goal]=ord("B")
        queries=np.array([(pos,f,h,phase) for t,pos,f,h,a in logs for phase in (0,1)],np.int32)
        output=np.zeros((len(queries),2,9),np.uint8)
        assert solver().station_capacity(bytes(observed),b.width,b.height,points,queries,len(queries),100,output)==1
        out=output.reshape(len(logs),2,2,9)
        for j,(t,p,f,h,a) in enumerate(logs):
            for mode,name in enumerate(("move","possible_wait")):
                s=out[j,:,mode,:].astype(bool);truth=int(t%2);s0,s1=s[:,0]
                both=s0 and s1;common=s[0,1:]&s[1,1:]
                flags={"actual":s[truth,0],"other_only":s[1-truth,0] and not s[truth,0],"both":both,
                       "common":common.any(),"loss":s[truth,0] and not s[truth,1+a],"common_loss":bool(common.any() and not common[a])}
                for k,val in flags.items():
                    if not val:continue
                    key=name+"_"+k;summary[key]+=1
                    rec=dict(t=t,p=p,fuel=f,health=h,own=a,mask=[np.flatnonzero(z[1:]).tolist() for z in s])
                    if key not in first or t<first[key]["t"]:first[key]=rec
                    if key not in last or t>last[key]["t"]:last[key]=rec
    put(path,encode(dict(geometry=r["geometry"],index=i,outcome=trip.status,steps=trip.n,graphs=len(groups),states=summary,first=first,last=last)))


def summarize():
    groups={};examples=[];files=[]
    for i in range(600):
        file=SURVEY/"known-finish"/f"{i:05}.json";files.append(file);r=json.loads(file.read_bytes())
        assert r["geometry"]==json.loads(source()[i])["geometry"]
        status="success" if r["outcome"]=="SUCCESS" else "failure";s=groups.setdefault(status,Counter())
        s.update(maps=1,steps=r["steps"],graphs=r["graphs"])
        for k,v in r["states"].items():s[k+"_maps"]+=1;s[k+"_states"]+=v
        if status=="failure" and "move_actual" in r["first"]:examples.append(dict(index=i,first=r["first"],last=r["last"]))
    from pack_selection_runs import archive
    archive("known-finish-evidence",files)
    record=dict(groups=groups,examples=examples,proceed=groups["failure"]["move_both_maps"]>0,
                plan=digest(HERE/"known-finish-plan.json"),solver=digest(SURVEY/"station_capacity.dll"),archive=digest(HERE/"known-finish-evidence.zip"))
    put(SURVEY/"known-finish-audit.json",encode(record));print(groups,record["proceed"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=2);args=p.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(args.workers) as pool:
        for j,_ in enumerate(pool.map(collect,range(600),chunksize=4)):
            if j%200==199:print(j+1,flush=True)
    summarize()
