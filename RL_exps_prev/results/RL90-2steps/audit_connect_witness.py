"""Extend SAT tree witnesses into connected mazes and replay the real training trajectory."""
from collections import Counter
import ctypes as ct
import json
import sys
import numpy as np
from audit_fuel_gradient import Board,Trip
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from clone_wave4 import env_for,MOVES,Status
from late_opportunities import teacher

def main():
    fn=ct.CDLL(str(SURVEY/"connect_witness.dll")).connect_witness
    ints=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    fn.argtypes=[ct.c_char_p]*3+[ct.c_int]*6+[ints,ct.c_int,ct.c_int,ct.c_uint,ct.c_void_p,ct.c_void_p,ints]
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    files=sorted((SURVEY/"generator-bound-cases").glob("*.json"));rows=[];counts=Counter()
    for file in files:
        case=json.loads(file.read_bytes())
        if case["tag"]!="last_viable" or "tree" not in case["witnesses"]:continue
        i,t=case["index"],case["t"];row=json.loads(raw[i]);b=Board(row);trip=Trip(b);w=b.width;h=b.height
        log=bytes.fromhex(json.loads((SURVEY/"late-opportunity-data"/f"{i:05}.json").read_bytes())["base"]["actions"])
        anchors=[]
        for j in range(t+1):
            _,_,_,f,hp,fd,rd,_,_=trip.snapshot();anchors.append([trip.p,fd,rd])
            if j<t:trip.step(log[j])
        p=trip.p;own=log[t];q=b.table[p][own];assert b.lengths["F"][q]>f-1
        first=ct.create_string_buffer(w*h);history=ct.create_string_buffer(w*h);stats=np.zeros(7,np.int32)
        assert fn("".join(row["grid"]).encode(),bytes(trip.memory),case["witnesses"]["tree"].encode(),w,h,row["fuel"],row["health"],
             q,f-1,np.asarray(anchors,np.int32),len(anchors),24000,291137201+i,first,history,stats)==1
        counts.update(cases=1,draws=int(stats[0]),gauges=int(stats[1]),placement=int(stats[2]),history=int(stats[3]),
                      cases_with_gauges=int(stats[1]>0),cases_with_placement=int(stats[2]>0),cases_with_history=int(stats[3]>0))
        models={}
        for name,buf,n in (("placement",first,stats[2]),("whole_history",history,stats[3])):
            if not n:continue
            g=buf.raw.decode();grid=[g[j:j+w] for j in range(0,len(g),w)]
            alt=dict(row,grid=grid);altb=Board(alt);shadow=Trip(altb);env=env_for(alt);old=env_for(row)
            match=True
            for j in range(t+1):
                shadow.snapshot();match=match and env.view==old.view
                if j<t:shadow.step(log[j]);env.step(MOVES[log[j]]);old.step(MOVES[log[j]])
            assert (shadow.p,shadow.f,shadow.h)==(p,trip.f,trip.h) and bytes(shadow.memory)==bytes(trip.memory)
            assert env.view==old.view and altb.lengths["F"][q]<=f-1
            if name=="whole_history":assert match
            oracle=teacher.Teacher(env.level);possible=oracle.scores(env)[own]<teacher.INF
            commands=bytearray()
            if possible:
                env.step(MOVES[own]);shadow.step(own);commands.append(own)
                while env.status==Status.RUNNING:
                    costs=oracle.scores(env);a=int(costs.argmin());assert costs[a]<teacher.INF
                    env.step(MOVES[a]);shadow.step(a);commands.append(a)
                assert env.status.name==shadow.status=="SUCCESS"
            models[name]=dict(grid=grid,whole_prefix=bool(match),viable=bool(possible),suffix=commands.hex())
        rows.append(dict(index=i,step=t,own=own,fuel=f,counts=stats[:4].tolist(),models=models,prefix=log[:t].hex()))
    put(SURVEY/"connected-witness-audit.json",encode(dict(plan=digest(HERE/"connected-witness-plan.json"),
        native=digest(SURVEY/"connect_witness.dll"),selection="all SAT tree witnesses of tight last-viable W9 actions",
        counts=counts,records=rows)))
    print(counts,[(r["index"],{k:(v["whole_prefix"],v["viable"]) for k,v in r["models"].items()}) for r in rows],flush=True)

if __name__=="__main__":main()
