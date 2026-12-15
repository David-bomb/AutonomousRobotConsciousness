"""Record train-only ordinary prefix and full-map labels for every legal action."""
import argparse
from importlib import import_module
import json
from banks import HERE,bank
from runtime_local import scores,previous,MOVES,eligible
from maze.environment import Environment,Status
from maze.levels import Level
from maze.grid import destination
Teacher=import_module("results.RL-2steps.shared.teacher").Teacher
def environment(r):
    level=Level.parse("\n".join([r["name"],f'{r["fuel"]} {r["health"]}',*r["grid"]]))
    return Environment(level,health_period=2)
def collect(r):
    e=environment(r);t=Teacher(e.level)
    pair=(None,None);seq=[];check=[]
    while e.status is Status.RUNNING and not e.refuels and not e.repairs:
        v=e.view
        q=scores(v,pair);a=int(q.argmax())
        if eligible(v):
            action=t.scores(e).tolist()
            check.append([e.steps,action])
        pair=previous(v);seq.append(a);e.step(MOVES[a])
    return dict(geometry=r["geometry"],name=r["name"],origin=e.level.start,f0=r["fuel"],h0=r["health"],
                seq=seq,labels=check,first="F" if e.refuels else "R" if e.repairs else None,status=e.status.name)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("split");ap.add_argument("--offset",type=int,default=0);ap.add_argument("--limit",type=int,default=10000);p=ap.parse_args()
    dest=HERE/(p.split+"-prefixes.jsonl");seen=set()
    if dest.exists():seen={json.loads(l)["geometry"] for l in dest.read_bytes().splitlines()}
    rows=bank(p.split)
    rows.sort(key=lambda r:(r["name"].split("-")[-1],r["tier"],r["name"]))
    with dest.open("a",encoding="utf8") as out:
        for r in rows[p.offset:p.offset+p.limit]:
            if r["geometry"] in seen:continue
            record=collect(r);out.write(json.dumps(record,separators=(",",":"))+"\n");out.flush()
            seen.add(r["geometry"])
            if len(seen)%20==0:print(p.split,len(seen),flush=True)
if __name__=="__main__":main()
