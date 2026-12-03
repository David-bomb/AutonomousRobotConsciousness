from collections import Counter
from functools import lru_cache
import hashlib,sys
from common import HERE,rows,env,step,w9,Status,read,write,sha,snapshot,legal
from domain import allowed_state,core,exact
from learner import prediction
from control import action
TH=(.10,.20,.35,.50)
def configurations(i):
    if i==103:
        assert read(HERE/"heads.json")["eligible"]
        hs=read(HERE/"heads.json")["heads"];rh=read(HERE/"terminal-fit.json")["terminal_head"]
        return dict(heads=hs,terminal_head=rh),{"w9":("w9",None),**{str(t):("main",t) for t in TH}}
    choice=read(HERE/"choice.json");return choice,{m:(m,choice["threshold"]) for m in ("w9","main","grammar","native","slope")}
def run(row,params,policies):
    @lru_cache(1000)
    def decide(v,old):
        own=w9(v,old);ds=dict.fromkeys(policies,own)
        if not allowed_state(v,old):return ds,None
        probs={};gp,mask,_,rev,q,*_=core(v,old)
        for tag,(m,t) in policies.items():
            if m=="w9":continue
            name="full" if m in ("slope","main") else m
            if name not in probs:probs[name]=exact(v,old,gp,rev) if name=="grammar" else prediction(v,old,params["heads"][name])
            ds[tag]=action(v,old,probs[name],t,params["terminal_head"] if m=="main" else None)
        return ds,probs.get("full")
    remain=list(policies);routes={};chosen={}
    while remain:
        e=env(row);old=(None,None);same=set(remain);lead=remain[0];word=[];over=[];first={"F":None,"R":None};after=None;ex=0
        while e.status is Status.RUNNING:
            v=e.view;ds,p=decide(v,old);own=ds["w9"];a=ds[lead];same={m for m in same if ds[m]==a}
            ex+=p is not None
            if a!=own:
                over.append(dict(step=e.steps,obs=snapshot(v),old=old,own=own,chosen=a,probabilities=None if p is None else p.tolist()))
            old=step(e,a);word.append(str(a));x,y=e.position;mark=e.level.grid[y][x]
            if mark in "FR":
                if first[mark] is None:first[mark]=e.steps
                if mark=="R" and first["F"] is not None and after is None:after=e.steps
        path="".join(word);h=hashlib.sha256(path.encode()).hexdigest();assert h not in routes and lead in same
        routes[h]=dict(actions=path,steps=e.steps,status=e.status.name,first=first,after=after,end=[list(e.position),e.fuel,e.health],critical=ex,overrides=over)
        for m in same:chosen[m]=h
        remain=[m for m in remain if m not in same]
    return dict(geometry=row["geometry"],name=row["name"],routes=routes,chosen=chosen)
def summarize(allrows):
    out={};pairs={}
    for tag in allrows[0]["chosen"]:
        c=Counter();gs=[];ls=[]
        for z in allrows:
            q=z["routes"][z["chosen"][tag]];b=z["routes"][z["chosen"]["w9"]];sx=q["status"]=="SUCCESS";sb=b["status"]=="SUCCESS"
            c["success"]+=sx;c["first_F"]+=q["first"]["F"] is not None;c["repair_after_F"]+=q["after"] is not None
            c["changed"]+=q["actions"]!=b["actions"];c["interventions"]+=len(q["overrides"]);c["eligible_steps"]+=q["critical"]
            if sx and not sb:gs.append(z["name"])
            if sb and not sx:ls.append(z["name"])
        out[tag]=dict(counts=c,gains=gs,losses=ls,net=len(gs)-len(ls))
    for a in out:
        for b in out:
            if a==b:continue
            gains=[];losses=[]
            for z in allrows:
                u=z["routes"][z["chosen"][a]]["status"]=="SUCCESS";v=z["routes"][z["chosen"][b]]["status"]=="SUCCESS"
                if u and not v:gains.append(z["name"])
                if v and not u:losses.append(z["name"])
            pairs[a+"|"+b]=dict(gains=gains,losses=losses)
    return dict(methods=out,pairs=pairs)
def stage(i):
    assert i in (101,102,103);cfg,names=configurations(i);records=[];files=[]
    if i!=103:assert read(HERE/"choice.json")["qualifies"]
    for row in rows(i):
        p=HERE/f"trips-{i}"/(row["name"]+".json")
        if not p.exists():write(p,run(row,cfg,names))
        r=read(p);assert set(r["chosen"])==set(names) and r["geometry"]==row["geometry"];records.append(r);files.append([r["geometry"],sha(p)])
    z=summarize(records);z["files"]=files;write(HERE/f"trips-{i}.json",z);print("natural",i,{m:s["counts"]["success"] for m,s in z["methods"].items()},flush=True)
def lock():
    assert not any((HERE/f"trips-{i}").exists() for i in (101,102));results=read(HERE/"trips-103.json")["methods"]
    t=max(TH,key=lambda x:(results[str(x)]["counts"]["success"],-len(results[str(x)]["losses"]),-x))
    obj=dict(threshold=t,qualifies=any(results[str(x)]["counts"]["changed"]>0 for x in TH),heads=read(HERE/"heads.json")["heads"],
         terminal_head=read(HERE/"terminal-fit.json")["terminal_head"],sources={f:sha(HERE/f) for f in ("plan.md","heads.json","terminal-fit.json","trips-103.json","freeze.json")})
    write(HERE/"choice.json",obj);print("frozen",t,obj["qualifies"],sha(HERE/"choice.json"),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="lock":lock()
    else:
        for s in sys.argv[1:]:stage(int(s))
