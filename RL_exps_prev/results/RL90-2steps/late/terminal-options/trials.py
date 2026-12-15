"""Physical branch sharing and optional one-shot ablation. Train labels stay outside the policy."""
import argparse,json
from collections import Counter
from functools import lru_cache
from banks import HERE,bank,save
from common import Status,MOVES,advance,clone,prefix,parent_action,previous
from route_policy import MENU,action,region
def records(split):
    p=HERE/(split+"-base.jsonl")
    return [] if not p.exists() else list(map(json.loads,p.read_bytes().splitlines()))
def from_base(split,r,step,group):
    seq=bytes.fromhex(r["base"]["actions"])
    return dict(split=split,index=r["index"],geometry=r["geometry"],group=group,step=step,prefix=seq[:step].hex(),expected=seq[step:].hex(),outcome=r["base"]["outcome"])
def anchors(kind):
    if kind in ("pilot","train","latefit"):
        hard=[];success=[];source={}
        for split in (("original",) if kind=="pilot" else ("fit",) if kind=="latefit" else ("original","fit")):
            for r in records(split):
                source[split,r["geometry"]]=r
                if r["late_failure"]:
                    ns=[r["late_failure"]["step"]]
                    if kind!="pilot" and len(r["difficult"])>=3:ns.append(r["difficult"][-3]["step"])
                    for t in sorted(set(ns)):hard.append(from_base(split,r,t,"natural_loss"))
                if r["successful"]:
                    ss=r["successful"];s=next((s for s in ss if not s["lattice"][2]),ss[0])
                    success.append((split,r,s))
        matched=[];seen=set()
        for hr in hard:
            rr=source[hr["split"],hr["geometry"]]
            h=min(rr["difficult"],key=lambda a:abs(a["step"]-hr["step"]))
            def cost(s):
                z=s[2]
                return (s[1]["geometry"] in seen,abs((h["stock"][0]-h["sensor"][0])-(z["stock"][0]-z["sensor"][0]))+
                  .32*abs(h["stock"][1]-z["stock"][1])+12*(h["lattice"][2]!=z["lattice"][2]))
            if not success:break
            sp,r,z=min(success,key=cost)
            if r["geometry"] in seen:break
            seen.add(r["geometry"]);matched.append(from_base(sp,r,z["step"],"natural_success"))
        return hard+matched
    if kind=="aug":
        path=HERE/"original-aug.jsonl";items=list(map(json.loads,path.read_bytes().splitlines()))
        ans=[]
        for x in items:
            after=bytes.fromhex(x["prefix"])
            ans.append(dict(split="original",index=x["index"],geometry=x["geometry"],group="augmented_"+("win" if x["base"]["outcome"]=="SUCCESS" else "loss"),
                       step=len(after),prefix=after.hex(),expected=x["base"]["actions"],outcome=x["base"]["outcome"]))
            m=x["matched"];ans.append(dict(split="original",index=x["index"],geometry=x["geometry"],group="detour_control",step=x["original_step"],
                prefix=m["prefix"],expected=m["actions"],outcome="SUCCESS"))
        return ans
    raise KeyError(kind)
@lru_cache(5)
def maps(split):return bank(split)
def configuration(name):
    if name in MENU:return MENU[name]
    if name.startswith("tree-"):
        from front import FRONT
        return FRONT[name]
    if name.startswith("actor-"):
        from option_actor import ACTORS
        return ACTORS[name]
    if name.startswith('branch'):
        return json.loads((HERE/'learned-tree.json').read_bytes())[name]
    if name.startswith('sample-'):
        from conditional import MENU as samples
        return samples[name]
    if name.startswith('risk-'):
        from risk_gate import MENU as risks
        return risks[name]
    if name.startswith('guard-'):
        from route_guard import MENU as guards
        return guards[name]
    if name.startswith('proof-'):
        from certified import MENU as proofs
        return proofs[name]
    if name.startswith('look-'):
        from visible_rollout import MENU as look
        return look[name]
    if name.startswith('safe-'):
        from safe_route import MENU as safe
        return safe[name]
    if name.startswith('frontier-'):
        from frontier_option import MENU as options
        return options[name]
    if name.startswith('routefit'):
        return json.loads((HERE/'learned-frontiers.json').read_bytes())[name]
    if name.startswith('effect-'):
        return json.loads((HERE/'effect-rules.json').read_bytes())[name]
    return json.loads((HERE/"learned-menu.json").read_bytes())[name]
def ride(r,anchor,names,one=False):
    aa=bytes.fromhex(anchor["prefix"]);e,h=prefix(r,aa)
    expected=bytes.fromhex(anchor.get("expected",""));known={}
    if expected:
        q=clone(e);qh=h
        for a in expected:
            known[q.view,qh]=a;qh=advance(q,a)
        assert q.status.name==anchor["outcome"]
    configs={n:configuration(n) for n in names};ids=list(names)+([n+":one" for n in names] if one else [])
    if not expected:ids.append("parent")
    out={}
    def rec(q,qh,tail,edits,group):
        while q.status is Status.RUNNING:
            v=q.view;k=v,qh;a=known.get(k)
            if a is None:a=known[k]=parent_action(v,qh)
            split={};pred={}
            for ident in group:
                name=ident.split(":")[0];b=a
                if name!="parent" and not (ident.endswith(":one") and edits):
                    if name not in pred:pred[name]=action(v,qh,a,configs[name])
                    b=pred[name]
                split.setdefault(b,[]).append(ident)
            if len(split)>1:
                for b,sub in split.items():
                    child=clone(q);nh=advance(child,b);fresh=edits+([[q.steps,a,b]] if a!=b else [])
                    rec(child,nh,tail+bytes([b]),fresh,sub)
                return
            b=next(iter(split))
            if b!=a:edits=edits+[[q.steps,a,b]]
            qh=advance(q,b);tail+=bytes([b])
        result=dict(actions=tail.hex(),outcome=q.status.name,steps=q.steps,edits=edits,refuels=q.refuels,repairs=q.repairs,fuel=q.fuel,health=q.health)
        for ident in group:out[ident]=result
    rec(e,h,b"",[],ids)
    if expected:out["parent"]=dict(actions=expected.hex(),outcome=anchor["outcome"],edits=[])
    return dict(geometry=r["geometry"],name=r["name"],split=anchor["split"],index=anchor["index"],group=anchor["group"],
                step=anchor["step"],prefix=anchor["prefix"],runs=out)
def summary(data):
    table={}
    for row in data:
        b=row["runs"]["parent"]["outcome"]=="SUCCESS"
        for name,r in row["runs"].items():
            ok=r["outcome"]=="SUCCESS"
            for key in ("all",row["group"]):
                c=table.setdefault(name,{}).setdefault(key,Counter())
                c.update(n=1,success=int(ok),rescued=int(ok and not b),lost=int(b and not ok),edited=int(bool(r["edits"])),changes=len(r["edits"]))
    return table
def batch(name,selected,names,one=False):
    dst=HERE/(name+".jsonl");data=[] if not dst.exists() else list(map(json.loads,dst.read_bytes().splitlines()))
    seen={(r["geometry"],r["step"],r["group"]) for r in data}
    with dst.open("a",encoding="utf8") as f:
        for a in selected:
            if (a["geometry"],a["step"],a["group"]) in seen:continue
            r=maps(a["split"])[a["index"]];assert r["geometry"]==a["geometry"]
            item=ride(r,a,names,one);f.write(json.dumps(item,separators=(",",":"))+"\n");f.flush();data.append(item)
            if len(data)%10==0:print(name,len(data),[(k,c["all"]["rescued"],c["all"]["lost"]) for k,c in summary(data).items()],flush=True)
    save(dst.with_suffix(".summary.json"),summary(data))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind");p.add_argument("output");p.add_argument("--names",nargs="+",default=list(MENU))
    p.add_argument("--limit",type=int,default=10000);p.add_argument("--offset",type=int,default=0);p.add_argument("--one",action="store_true");a=p.parse_args()
    menu=anchors(a.kind);save(HERE/(a.output+"-anchors.json"),menu)
    batch(a.output,menu[a.offset:a.offset+a.limit],a.names,a.one)
