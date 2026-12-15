"""Compare early-action credit with and without handing the identical physical prefix to the old guide."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import ctypes as ct
import json
import numpy as np
from audit_fuel_gradient import Board,Trip
from closed_branch_pilot import source
from prepare_wave3 import HERE,SURVEY,digest,encode,put


@lru_cache(1)
def native():
    dll=ct.CDLL(str(SURVEY/"credit_tail.dll"))
    dll.credit_board.argtypes=[ct.c_char_p]+[ct.c_int]*4
    dll.credit_suffix.argtypes=[ct.c_int]*4+[np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS"),
        ct.c_int,np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")]
    return dll


def collect(i):
    directory=SURVEY/"terminal-credit-data";directory.mkdir(exist_ok=True);path=directory/f"{i:05}.json"
    if path.is_file():return
    row=json.loads(source()[i]);b=Board(row)
    tree=json.loads((SURVEY/"sequential-return-data"/path.name).read_bytes())
    assert tree["geometry"]==row["geometry"]
    assert native().credit_board("".join(row["grid"]).encode(),b.width,b.height,row["fuel"],row["health"])==1
    cases={};cache={}
    for k,leaf in tree["leaves"].items():
        seq=bytes.fromhex(leaf["actions"]);t=Trip(b);prefix=None;teacher=None
        for a in seq:
            t.step(a)
            if prefix is None and len(t.first)==2 and t.status=="RUNNING":
                prefix=t.n;state=(t.p,t.f,t.h,t.n)
                if state not in cache:
                    arr=np.zeros(8*b.width*b.height+1,np.uint8);result=np.zeros(5,np.int32)
                    n=native().credit_suffix(*state,arr,len(arr),result);assert n>0
                    guided=Trip(b);guided.p,guided.f,guided.h,guided.n=state
                    for move in arr[:n]:guided.step(int(move))
                    assert (guided.status=="SUCCESS",guided.p,guided.f,guided.h,guided.n)==(
                        result[0]==1,*map(int,result[1:]))
                    assert guided.status!="RUNNING"
                    cache[state]=dict(actions=arr[:n].tobytes().hex(),outcome=guided.status,steps=guided.n,f=guided.f,h=guided.h)
                teacher=cache[state]
        assert (t.status,t.n,t.services["F"],t.services["R"])==(leaf["outcome"],leaf["steps"],leaf["refuels"],leaf["repairs"])
        cases[k]=dict(prefix=prefix,tail=teacher,ordinary=t.status,steps=t.n,visits=t.services)
    put(path,encode(dict(index=i,geometry=row["geometry"],cases=cases)))


def summarize():
    files=sorted((SURVEY/"terminal-credit-data").glob("*.json"));assert len(files)==1600
    totals=Counter();baseline=Counter();credit=Counter();cross=Counter();proxies=Counter();ids=[]
    for p in files:
        r=json.loads(p.read_bytes());tree=json.loads((SURVEY/"sequential-return-data"/p.name).read_bytes())
        tables={};flags=set()
        for key,c in r["cases"].items():
            old=c["ordinary"]=="SUCCESS";new=c["tail"]["outcome"]=="SUCCESS" if c["tail"] else old
            visits=sum(c["visits"].values())
            tables[key]=(int(old),int(new),visits)
            flags.add((old,new))
            cnt=dict(leaves=1,w9=int(old),guide=int(new),handovers=int(c["tail"] is not None),
                     gain=int(new and not old),loss=int(old and not new),original_actions=c["steps"],
                     checked_guide_actions=c["tail"]["steps"]-c["prefix"] if c["tail"] else 0)
            totals.update(cnt)
            if "1" not in key:baseline.update(cnt)
        if (False,True) in flags:totals["gain_maps"]+=1
        if (True,False) in flags:totals["loss_maps"]+=1
        changed=False
        for node in tree["nodes"]:
            branches=[next(tables[k] for k in tables if k.startswith(node+j) and "1" not in k[len(node)+1:]) for j in "01"]
            (a,b,v),(aa,bb,vv)=branches;delta=aa-a;new_delta=bb-b;changed|=delta!=new_delta
            cross[f"{delta:+d} to {new_delta:+d}"]+=1
            credit.update(nodes=1,changed=int(delta!=new_delta),strict_reversal=int(delta*new_delta<0),
                          erased=int(delta!=0 and new_delta==0),introduced=int(delta==0 and new_delta!=0))
            if delta:
                proxies["different_finish"]+=1
                sign=int(vv>v)-int(vv<v)
                proxies["more_services_favors_failure"]+=int(sign*delta<0)
                proxies["equal_services"]+=int(not sign)
                proxies["more_services_favors_finish"]+=int(sign*delta>0)
        if changed:ids.append(r["index"])
    from pack_selection_runs import archive
    archive("terminal-credit",files)
    brief=HERE.parent/"diplom-rl90-terminal-credit/brief.json"
    result=dict(maps=len(files),all_branches=totals,w9_routes=baseline,credit=credit,credit_table=cross,
                different_credit_maps=ids,service_count_proxy=proxies,fit=len(ids)>=10,
                archive=digest(HERE/"terminal-credit.zip"),guide=digest(SURVEY/"vector_stage.cpp"),brief=digest(brief))
    put(SURVEY/"terminal-credit.json",encode(result))
    print(totals,baseline,credit,proxies,"changed maps",len(ids),flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(2) as pool:
        for j,_ in enumerate(pool.map(collect,range(1600),chunksize=4)):
            if j%400==399:print(j+1,flush=True)
    summarize()
