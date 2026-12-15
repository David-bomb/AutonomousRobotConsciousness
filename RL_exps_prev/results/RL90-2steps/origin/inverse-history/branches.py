"""Actual one-action counterfactuals at matched training prefixes selected before suffix evaluation."""
import json
from collections import Counter
from banks import HERE,bank,save
from collect import environment
from evaluate import clone
from runtime_local import np,MOVES,previous,scores
from maze.environment import Status
from model import predict
def menu():
    ds=np.load(HERE/"fit-features.npz");mask=ds["mask"];own=ds["own"];groups=ds["groups"];steps=ds["steps"]
    idx=np.arange(len(mask));q={}
    for m in ("none","old","true","inv","rank"):
        x=np.load(HERE/"fit-rank.npz")["rank"] if m=="rank" else ds[m]
        p=np.concatenate([predict(m,x[ix],mask[ix]) for ix in np.array_split(idx,12)])
        val=.35*p[:,:,0]+.65*p[:,:,1]+.10*ds["none"][:,:,1]
        q[m]=np.where(mask,val,-100)
    samples=[]
    for i in idx:
        b=own[i];actions={name:int(z[i].argmax()) for name,z in q.items()};d=ds["labels"][i]
        for a in sorted(set(actions.values())-{b}):
            if d[b]>=10**7>d[a]:typ="critical"
            elif a==actions["true"] and a!=actions["old"]:typ="true-origin"
            elif a in (actions["rank"],actions["inv"]) and a not in (actions["old"],actions["none"]):typ="inferred-origin"
            else:typ="other"
            confidence=max(float(z[i,a]-z[i,b]) for z in q.values())
            samples.append(dict(group=int(groups[i]),step=int(steps[i]),parent=int(b),alternative=int(a),stratum=typ,
                                teacher_parent=int(d[b]),teacher_alt=int(d[a]),proposals=actions,confidence=confidence))
    chosen=[];used=set()
    for typ in ("critical","true-origin","inferred-origin","other"):
        count=0
        for s in sorted(samples,key=lambda v:-v["confidence"]):
            if s["stratum"]!=typ or s["group"] in used:continue
            chosen.append(s);used.add(s["group"]);count+=1
            if count==14:break
    save(HERE/"branch-menu.json",dict(selected=chosen));return chosen
def roll(e,h,first):
    moves=[];fs=None
    while e.status is Status.RUNNING:
        v=e.view;a=first if not moves else int(scores(v,h).argmax())
        h=previous(v);e.step(MOVES[a]);moves.append(str(a))
        if fs is None and (e.refuels or e.repairs):fs=[e.steps,"F" if e.refuels else "R",list(e.position),e.fuel,e.health]
    return dict(status=e.status.name,actions="".join(moves),first=fs,fuel=e.fuel,health=e.health,refuels=e.refuels,repairs=e.repairs)
def main():
    chosen=menu();rows={r["geometry"]:r for r in bank("fit")};recs=[json.loads(l) for l in (HERE/"fit-prefixes.jsonl").read_bytes().splitlines()]
    path=HERE/"branch-returns.jsonl";data=[] if not path.exists() else list(map(json.loads,path.read_bytes().splitlines()))
    done={z["geometry"] for z in data}
    with path.open("a",encoding="utf8") as stream:
        for s in chosen:
            rec=recs[s["group"]];r=rows[rec["geometry"]]
            if r["geometry"] in done:continue
            e=environment(r);h=(None,None);prefix=rec["seq"][:s["step"]]
            for a in prefix:
                v=e.view;e.step(MOVES[a]);h=previous(v)
            assert scores(e.view,h).argmax()==s["parent"]
            result=dict(geometry=r["geometry"],prefix=prefix,decision=s,
                        parent=roll(clone(e),h,s["parent"]),alternate=roll(clone(e),h,s["alternative"]))
            data.append(result);stream.write(json.dumps(result,separators=(",",":"))+"\n");stream.flush()
            if len(data)%5==0:print("physical branches",len(data),flush=True)
    table={}
    for r in data:
        c=table.setdefault(r["decision"]["stratum"],Counter());a=r["alternate"]["status"]=="SUCCESS";b=r["parent"]["status"]=="SUCCESS"
        c.update(n=1,plus=int(a and not b),minus=int(b and not a),stable_success=int(a and b),stable_failure=int(not a and not b))
    save(HERE/"branch-returns.summary.json",table);print(table,flush=True)
if __name__=="__main__":main()
