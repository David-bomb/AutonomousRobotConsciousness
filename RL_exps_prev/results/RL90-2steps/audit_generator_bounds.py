"""Check propagated facts on training mazes and attempt a certificate for each tight parent action."""
import argparse
from collections import Counter
import json
import sys
import numpy as np
from audit_fuel_gradient import Board,Trip
from audit_joint_constraints import check_witness
from prepare_wave3 import HERE,ROOT,SURVEY,digest,encode,put
sys.path.insert(0,str(SURVEY))
from generator_bounds import infer,WALL,UNKNOWN
from generator_query import query

FAMILIES=("tree","loops","rooms")
def truth_family(row):return row["family"] if row["family"] in FAMILIES else "tree"

def masks():
    raw=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    rng=np.random.default_rng(29113693);by={}
    for line in raw[:1200]:
        row=json.loads(line);grid="".join(row["grid"]).encode();w=len(row["grid"][0]);h=len(row["grid"]);goal=grid.index(b"B")
        kind=truth_family(row);g=by.setdefault(row["family"],Counter());g["maps"]+=1
        for visibility in (1.,.1,.35,.6):
            src=np.frombuffer(grid,np.uint8);visible=(rng.random(len(src))<visibility)|np.isin(src,list(b"ABFR"))
            memory=np.where(visible,src,UNKNOWN).astype(np.uint8).tobytes()
            forced=infer(memory,w,h,goal,kind)
            assert forced is not None
            known=np.frombuffer(forced,np.uint8)!=UNKNOWN
            assert np.array_equal((np.frombuffer(forced,np.uint8)==WALL)[known],(src==WALL)[known])
            g.update(masks=1,forced=int((known & ~visible).sum()))
            if visibility==1:
                b=Board(row);p=b.start;fd=b.lengths["F"][p];rd=b.lengths["R"][p]
                for action,q in enumerate(b.table[p]):
                    if q==p:continue
                    out,witness,_=query(memory,w,h,p,p,goal,fd,rd,-1,-1,q,fd-1,kind,10000)
                    assert (out=="sat")==bool(b.lengths["F"][q]<fd) and out!="unknown"
                    if witness:check_witness(witness,memory,w,h,p,p,goal,fd,rd,-1,-1,q,fd-1,True)
                    g["full_actions"]+=1
    put(SURVEY/"generator-bounds-masks.json",encode(by));print(by,flush=True)

def real(start,end):
    rows=(ROOT/"results/E-0016/sequence/spatial/large.jsonl").read_bytes().splitlines()
    files=sorted((SURVEY/"joint-constraint-cases").glob("*.json"))
    out=SURVEY/"generator-bound-cases";out.mkdir(exist_ok=True)
    cases=[r for f in files if (r:=json.loads(f.read_bytes()))["tests"]]
    for i in range(start,min(end,len(cases))):
        r=cases[i];dest=out/f"{i:04}.json"
        if dest.is_file():continue
        row=json.loads(rows[r["index"]]);b=Board(row);trip=Trip(b);w=b.width
        log=bytes.fromhex(json.loads((SURVEY/"late-opportunity-data"/f"{r['index']:05}.json").read_bytes())["base"]["actions"])
        pf=pr=-1;prev=trip.p
        for a in log[:r["step"]]:
            _,_,_,_,_,pf,pr,_,_=trip.snapshot();prev=trip.p;trip.step(a)
        _,_,_,fuel,hp,fd,rd,_,_=trip.snapshot();raw=bytes(trip.memory)
        q=b.table[trip.p][r["own"]];actual=b.lengths["F"][q]<fuel;answers={};models={}
        for kind in FAMILIES:
            ans,model,info=query(raw,w,b.height,trip.p,prev,b.goal,fd,rd,pf,pr,q,fuel-1,kind)
            if actual and kind==truth_family(row):assert ans!="unsat"
            if model:
                check_witness(model,raw,w,b.height,trip.p,prev,b.goal,fd,rd,pf,pr,q,fuel-1,True)
                models[kind]=model.decode()
            answers[kind]=[ans,info]
        verdict="sat" if models else "unsat" if all(v[0]=="unsat" for v in answers.values()) else "unknown"
        put(dest,encode(dict(id=r["n"],index=r["index"],t=r["step"],tag=r["tag"],actual=actual,verdict=verdict,
                            true_family=row["family"],families=answers,witnesses=models,generic=r["tests"][str(r["own"])]["answers"])))
        if (i+1-start)%10==0:print(i+1,flush=True)

def summary():
    files=sorted((SURVEY/"generator-bound-cases").glob("*.json"))
    assert len(files)==sum(bool(json.loads(f.read_bytes())["tests"]) for f in (SURVEY/"joint-constraint-cases").glob("*.json"))
    groups={}
    for f in files:
        r=json.loads(f.read_bytes());g=groups.setdefault(r["tag"],Counter())
        g.update(cases=1,actual_allowed=int(r["actual"]));g[r["verdict"]]+=1;g["generic_"+r["generic"][1][0]]+=1
    from pack_selection_runs import archive
    archive("generator-bound-witnesses",files)
    put(SURVEY/"generator-bounds-audit.json",encode(dict(groups=groups,scope="incumbent first move on fixed tight mandatory-F diagnostics",
        masks=digest(SURVEY/"generator-bounds-masks.json"),plan=digest(HERE/"generator-bounds-plan.json"),
        archive=digest(HERE/"generator-bound-witnesses.zip"))))
    print(groups,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("masks","real","summary"));p.add_argument("bounds",nargs="*",type=int)
    a=p.parse_args()
    if a.mode=="masks":masks()
    elif a.mode=="real":real(*a.bounds)
    else:summary()
