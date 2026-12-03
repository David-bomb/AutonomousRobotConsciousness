"""Physically compare candidate paths, sharing identical states until their actions differ."""
import argparse
from collections import Counter
from copy import copy
import json
from banks import HERE,bank,save
from collect import environment
from runtime_local import MOVES,previous,scores,eligible
from maze.environment import Status
def clone(e):
    c=copy(e);c._memory=copy(e._memory);return c
def trip(r,choices,oldref,sealed=None):
    e=environment(r);start=e.position[0]+e.position[1]*len(e.view.memory[0]);out={}
    ref_actions={}  # previous real pair is part of every shared continuation
    if oldref:
        ev=environment(r);h=(None,None)
        for symbol in oldref["actions"]:
            v=ev.view;a=int(symbol);ref_actions[v,h]=a;ev.step(MOVES[a]);h=previous(v)
        assert ev.status.name==oldref["status"]
    def record(e,acts,edits,fst):
        return dict(status=e.status.name,actions=acts,edits=edits,first=fst,fuel=e.fuel,health=e.health,
                    refuels=e.refuels,repairs=e.repairs)
    def ride(e,h,acts,edits,names,fst):
        while e.status is Status.RUNNING:
            if fst is None and (e.refuels or e.repairs):
                fst=[e.steps,"F" if e.refuels else "R",list(e.position),e.fuel,e.health]
            v=e.view;key=v,h;b=ref_actions.get(key)
            if b is None:b=ref_actions[key]=int(scores(v,h).argmax())
            moves={};need=any(i!="parent" for i in names) and eligible(v)
            vals={}
            if need and sealed is None:
                from model import predictions
                vals=predictions(v,h,{i.split("-")[0] for i in names if i!="parent"},(start,e.steps))
            for name in names:
                a=b
                if need and name!="parent" and sealed is not None:
                    a=int(sealed.scores(v,h).argmax())
                elif need and name!="parent":
                    from model import action
                    mode,variant=name.split("-")
                    if mode in vals:a=action(vals[mode],variant)
                moves.setdefault(a,[]).append(name)
            newh=previous(v)
            if len(moves)>1:
                for a,ns in moves.items():
                    c=clone(e);c.step(MOVES[a])
                    ride(c,newh,acts+str(a),edits+([[e.steps,b,a]] if a!=b else []),ns,fst)
                return
            a=next(iter(moves));acts+=str(a);edits+=([[e.steps,b,a]] if a!=b else [])
            e.step(MOVES[a]);h=newh
        if fst is None and (e.refuels or e.repairs):fst=[e.steps,"F" if e.refuels else "R",list(e.position),e.fuel,e.health]
        for name in names:out[name]=record(e,acts,edits,fst)
    if oldref:out["parent"]=oldref
    targets=list(choices)+([] if oldref else ["parent"])
    if targets:ride(e,(None,None),"",[],targets,None)
    return dict(geometry=r["geometry"],name=r["name"],runs=out)
def summary(rows):
    table={}
    for row in rows:
        runs=row["runs"];b=runs["parent"];base=b["status"]=="SUCCESS"
        for name,r in runs.items():
            c=table.setdefault(name,Counter());ok=r["status"]=="SUCCESS"
            c.update(n=1,success=ok,rescued=ok and not base,lost=base and not ok,edited=bool(r["edits"]),changes=len(r["edits"]))
    return {k:dict(v) for k,v in table.items()}
def main():
    a=argparse.ArgumentParser();a.add_argument("split");a.add_argument("out");a.add_argument("--names",nargs="*",default=[])
    a.add_argument("--ref");a.add_argument("--limit",type=int,default=1000);a.add_argument("--offset",type=int,default=0);p=a.parse_args()
    sealed=None
    if p.split in ("first","second"):
        assert (HERE/"freeze.json").is_file() and [json.loads((HERE/"freeze.json").read_bytes())["candidate"]]==p.names
        from inverse_policy import load
        sealed=load()
    dest=HERE/(p.out+".jsonl");past=[]
    if dest.exists():past=list(map(json.loads,dest.read_bytes().splitlines()))
    known={r["geometry"] for r in past}
    archive={} if not p.ref else {r["geometry"]:r["runs"]["parent"] for r in map(json.loads,(HERE/(p.ref+".jsonl")).read_bytes().splitlines())}
    rows=bank(p.split);rows.sort(key=lambda r:(r["name"].split("-")[-1],r["tier"],r["name"]))
    with dest.open("a",encoding="utf8") as f:
        for r in rows[p.offset:p.offset+p.limit]:
            if r["geometry"] in known:continue
            item=trip(r,p.names,archive.get(r["geometry"]),sealed);past.append(item)
            f.write(json.dumps(item,separators=(",",":"))+"\n");f.flush()
            if len(past)%10==0:print(len(past),summary(past),flush=True)
    save(HERE/(p.out+".summary.json"),summary(past))
if __name__=="__main__":main()
