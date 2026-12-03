from collections import Counter
import hashlib,sys
from common import HERE,env,rows,step,Status,w9,read,write,sha,reset_cache
from model import data,value
THRESHOLDS=(-.08,-.03,0.,.03,.08)
def configured(stage):
    if stage==103:
        h=read(HERE/"heads.json")["heads"]["all"]
        return {"w9":None,**{str(t):(h,t) for t in THRESHOLDS}}
    choice=read(HERE/"choice.json")
    return {"w9":None,**{k:(head,choice["threshold"]) for k,head in choice["heads"].items()}}
def runmap(row,models):
    reset_cache();data.cache_clear();remain=list(models);selected={};trips={}
    while remain:
        e=env(row);lead=remain[0];same=set(remain);old=(None,None);actions=[];over=[];svc={"F":None,"R":None};after=None;last=None;visits=[]
        while e.status is Status.RUNNING:
            v=e.view;own,alt,x=data(v,old);ds=dict.fromkeys(same,own)
            if x is not None:
                for name in same:
                    if models[name] is None:continue
                    head,th=models[name]
                    if value(x,head)>th:ds[name]=alt
            a=ds[lead];same={k for k in same if ds[k]==a}
            if a!=own:over.append([e.steps,own,a,v.fuel_distance,v.repair_distance,v.fuel,v.health,old])
            old=step(e,a);actions.append(str(a));x,y=e.position;c=e.level.grid[y][x]
            if c in "FR":
                if c!=last:visits.append([e.steps,c,e.fuel,e.health])
                if svc[c] is None:svc[c]=e.steps
                if c=="R" and svc["F"] is not None and after is None:after=e.steps
            last=c
        word="".join(actions);h=hashlib.sha256(word.encode()).hexdigest();assert h not in trips and lead in same
        trips[h]=dict(actions=word,status=e.status.name,steps=e.steps,end=[list(e.position),e.fuel,e.health],first=svc,
                      repair_after_F=after,visits=visits,overrides=over)
        selected.update(dict.fromkeys(same,h));remain=[k for k in remain if k not in same]
    return dict(geometry=row["geometry"],name=row["name"],chosen=selected,trips=trips)
def summarize(rs):
    out={}
    for m in rs[0]["chosen"]:
        c=Counter();g=[];l=[]
        for r in rs:
            x=r["trips"][r["chosen"][m]];b=r["trips"][r["chosen"]["w9"]];wx=x["status"]=="SUCCESS";wb=b["status"]=="SUCCESS"
            c["success"]+=wx;c["F"]+=x["first"]["F"] is not None;c["R"]+=x["first"]["R"] is not None;c["R_after_F"]+=x["repair_after_F"] is not None
            c["changed"]+=x["actions"]!=b["actions"];c["interventions"]+=len(x["overrides"])
            if wx and not wb:g.append(r["name"])
            if wb and not wx:l.append(r["name"])
        out[m]=dict(counts=c,gains=g,losses=l,net=len(g)-len(l))
    return out
def evaluate(stage):
    assert stage in (101,102,103,114,115,116,117)
    if stage in (101,102):assert read(HERE/"internal.json")["qualified"]
    if stage!=103:assert (HERE/"choice.json").exists()
    configs=configured(stage);records=[];manifest=[]
    for row in rows(stage):
        p=HERE/f"autonomous-{stage}"/(row["name"]+".json")
        if not p.exists():write(p,runmap(row,configs))
        z=read(p);assert z["geometry"]==row["geometry"] and set(z["chosen"])==set(configs)
        records.append(z);manifest.append([row["geometry"],sha(p)])
    sums=summarize(records);write(HERE/f"autonomous-{stage}.json",dict(methods=sums,records=manifest))
    print("autonomous",stage,{m:v["counts"]["success"] for m,v in sums.items()},flush=True)
def lock():
    assert not list(HERE.glob("autonomous-11*")) and not any((HERE/f"options-{i}").exists() for i in range(114,118))
    pick=read(HERE/"autonomous-103.json")["methods"]
    th=max(THRESHOLDS,key=lambda x:(pick[str(x)]["counts"]["success"],-len(pick[str(x)]["losses"]),x))
    p=HERE/"choice.json";doc=dict(threshold=th,heads=read(HERE/"heads.json")["heads"],training=sha(HERE/"diagnostic-lock.json"),pick=sha(HERE/"autonomous-103.json"),
        core=sha(HERE/"pre-physical.json"),pick_net=pick[str(th)]["net"])
    if p.exists():assert read(p)==doc
    else:write(p,doc)
    print("locked stationary heads",th,sha(p),flush=True)
def internal():
    b={str(i):read(HERE/f"autonomous-{i}.json")["methods"] for i in range(114,118)};rows_=[v["all"]["net"] for v in b.values()]
    choice=read(HERE/"choice.json");gate=sum(rows_)>=2 and min(rows_)>=-1 and choice["pick_net"]>=0
    write(HERE/"internal.json",dict(banks=b,nets=rows_,qualified=gate,choice=sha(HERE/"choice.json")))
    print("qualification",rows_,gate,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="lock":lock()
    elif sys.argv[1]=="internal":internal()
    else:
        for a in sys.argv[1:]:evaluate(int(a))
