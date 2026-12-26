"""Forecasts along real primary transfer trips, scored only with the required unmodified W9 continuation."""
from collections import Counter
import gzip
import json
import sys
import numpy as np
import torch
from seq_banks import HERE,rows,put,sha
import seq_policy as P
from seq_data import level,step
from maze.environment import Environment
from seq_fit import KINDS
def rnd(a):return np.asarray(a,np.float64).round(5).tolist()
def observed(trip,first):
    e=trip["first" if first else "second"]
    if e is None:return dict(kind=trip["status"],step=trip["steps"],stock=None)
    kind=e["kind"] if e["status"]=="RUNNING" else e["status"]
    return dict(kind=kind,step=e["step"],stock=(2*e["health"] if kind=="F" else e["fuel"] if kind=="R" else None))
def run(split):
    torch.set_num_threads(1)
    long=P.load((HERE/"frozen.pt").read_bytes());short=P.load((HERE/"short.pt").read_bytes());examples=[];measures={}
    for row in rows(split):
        trip=json.loads((HERE/split/(row["name"]+".json")).read_bytes())["arms"]["long"];phase="pre";ss=[];pair=(None,None)
        e=Environment(level(row),health_period=2);first,last=observed(trip,True),observed(trip,False);seq=bytes.fromhex(trip["actions"])
        for t,a in enumerate(seq[:last["step"]]):
            v=e.view;q=P.F.parent.reference(v,pair);ordinary=P.F.ordinary(v,pair);ph=P.F.phase(v)
            lu,m,proof,base,_=P.estimate(long.models,v,pair);su,*_=P.estimate(short.models,v,pair)
            score=base if ph==3 else P.choose_scores((lu,m,proof,base,ph),long.cfg)
            assert score.argmax()==a
            stored={}
            for k,o in (("long",lu.mean(0)),("short",su.mean(0))):
                stored[k]=dict(event=rnd(o[:,:6]),est_time=rnd(np.expm1(3*np.clip(o[:,6],0,3))),stock_ticks=rnd(45*o[:,7]),
                               survive=rnd(o[:,8]),utility=rnd(o[:,12]),relative=rnd(o[:,13]))
            ss.append(dict(step=t,position=list(v.position),fuel=v.fuel,health=v.health,readings=[v.fuel_distance,v.repair_distance],
                     actual_previous=pair,phase=phase,visible_phase=ph,action=a,W9=int(q.argmax()),anchor=int(ordinary.argmax()),
                     legal=m.astype(int).tolist(),admissible=proof.astype(int).tolist(),scores=rnd(score),forecasts=stored))
            pair,k=step(e,a)
            if phase=="pre" and k:phase=k
        for horizon,endpoint in (("short",first),("long",last)):
            relevant=[s for s in ss if s["step"]<endpoint["step"] and (horizon=="long" or s["phase"]=="pre")]
            change=max((s["step"] for s in relevant if s["action"]!=s["W9"]),default=-1);seen=set()
            for state in relevant:
                sample=state["step"]>=change
                state["W9_suffix_"+horizon]=sample
                if not sample:continue
                phase=state["phase"];a=state["action"];o=state["forecasts"][horizon];c=KINDS.index(endpoint["kind"])
                groups=["all",phase]
                if phase not in seen:groups.append("one_per_map_in_"+phase)
                seen.add(phase)
                for group in groups:
                    m=measures.setdefault(horizon+"/"+group,Counter());m["n"]+=1;m["correct"]+=int(np.argmax(o["event"][a])==c)
                    m["time_error"]+=abs(o["est_time"][a]-(endpoint["step"]-state["step"]));m["reach_squared_error"]+=(o["survive"][a]-int(c<3))**2
                    if endpoint["stock"] is not None:m["contact_n"]+=1;m["stock_error"]+=abs(o["stock_ticks"][a]-endpoint["stock"])
        examples.append(dict(geometry=row["geometry"],name=row["name"],first=first,long=last,states=ss))
        P.F.clear()
    archive=HERE/(split+"-public-forecasts.json.gz")
    if not archive.exists():
        with archive.open("wb") as stream,gzip.GzipFile(fileobj=stream,mode="wb",mtime=0) as z:
            z.write(json.dumps(examples,separators=(",",":")).encode())
    put(HERE/(split+"-conditional-forecasts.json"),dict(n=len(examples),steps=sum(len(v["states"]) for v in examples),
        measures=measures,archive_sha256=sha(archive),scope="Unbranched primary trips. A conditional row requires that all actual actions after that choice and before the relevant endpoint matched stock W9. Raw all-action forecasts stored rounded to five decimals."))
    print(split,len(examples),flush=True)
if __name__=="__main__":
    for s in sys.argv[1:]:run(s)
