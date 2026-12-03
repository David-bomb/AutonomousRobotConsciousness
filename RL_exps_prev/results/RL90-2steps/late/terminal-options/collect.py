"""Collect full ordinary trajectories and viable, physically reachable difficult late entries."""
import argparse,json,zipfile
from collections import Counter
from importlib import import_module
from banks import HERE,DIAG,bank,save
from common import env,prefix,advance,parent_action,Status,fields,late,clone,previous
Teacher=import_module("results.RL-2steps.shared.teacher").Teacher
def run(r):
    e=env(r);h=(None,None);a=bytearray()
    while e.status is Status.RUNNING:
        move=parent_action(e.view,h);a.append(move);h=advance(e,move)
    return dict(actions=a.hex(),outcome=e.status.name)
def phase(e):
    v=e.view;x,st=fields(v,False);xx,prior=fields(v,True)
    return dict(step=e.steps,status=e.status.name,position=v.position,stock=[v.fuel,v.health],sensor=list(previous(v)),stations=[e.refuels,e.repairs],
                actual=list(st[:3]),lattice=list(prior[:3]),unknown=sum(s.count("?") for s in v.memory))
def first_loss(r,seq,oracle):
    def score(t):
        e,_=prefix(r,seq[:t]);return e.status is Status.RUNNING and min(oracle.scores(e))<10**8
    if not score(0):return None
    lo,hi=0,len(seq)
    while lo+1<hi:
        mid=(lo+hi)//2
        if score(mid):lo=mid
        else:hi=mid
    return lo
def collect(r,base,known=None):
    seq=bytes.fromhex(base["actions"]);failed=base["outcome"]!="SUCCESS"
    if failed and known is None:
        tt=Teacher(env(r).level);known=first_loss(r,seq,tt)
    entry=None;before=[];success=[]
    if failed and known is not None:
        e,_=prefix(r,seq[:known])
        if e.refuels and e.repairs and late().decide(e.view) is not None:
            entry=phase(e)
            for t in sorted({max(0,known-d) for d in (0,8,24,64,140)}):
                q,_=prefix(r,seq[:t])
                if q.refuels and q.repairs:before.append(phase(q))
    if not failed:
        # Sample actually committed exploration and reserve pressure, separated in
        # time. Screening uses ordinary stocks and a stratified grid of times.
        e=env(r);candidates=[]
        for t,a in enumerate(seq):
            if e.refuels and e.repairs and t%11==0:
                v=e.view;ds=min(v.fuel-v.fuel_distance,2*v.health-1-v.repair_distance)
                if ds<30 or t%55==0:candidates.append((abs(ds-5),t))
            advance(e,a)
        for _,t in sorted(candidates):
            if any(abs(t-other["step"])<36 for other in success):continue
            e,_=prefix(r,seq[:t]);info=phase(e)
            if not info["actual"][0]:success.append(info)
            if len(success)>=3:break
    return dict(geometry=r["geometry"],name=r["name"],base=base,first_loss=known,late_failure=entry,
                difficult=before,successful=success)
def main():
    p=argparse.ArgumentParser();p.add_argument("split");p.add_argument("--offset",type=int,default=0);p.add_argument("--limit",type=int,default=5000);p.add_argument("--shard",default="");a=p.parse_args()
    rows=bank(a.split);path=HERE/(a.split+a.shard+"-base.jsonl");past=[]
    if path.exists():past=[json.loads(l) for l in path.read_bytes().splitlines()]
    seen={z["geometry"] for z in past}
    old=zipfile.ZipFile(DIAG) if a.split=="original" else None
    with path.open("a",encoding="utf8") as out:
        for i,r in enumerate(rows[a.offset:a.offset+a.limit],a.offset):
            if r["geometry"] in seen:continue
            if old:
                src=json.loads(old.read(f"survey/late-opportunity-data/{i:05}.json"));assert r["geometry"]==src["geometry"]
                q=collect(r,src["base"],src["first_irreversible"])
            else:q=collect(r,run(r))
            q["index"]=i;out.write(json.dumps(q,separators=(",",":"))+"\n");out.flush();past.append(q)
            if len(past)%20==0:print(a.split,len(past),sum(x["late_failure"] is not None for x in past),flush=True)
    save(path.with_suffix(".summary.json"),dict(n=len(past),success=sum(x["base"]["outcome"]=="SUCCESS" for x in past),
          hard=sum(bool(x["late_failure"]) for x in past),difficult=sum(len(x["difficult"]) for x in past),successful=sum(len(x["successful"]) for x in past)))
if __name__=="__main__":main()
