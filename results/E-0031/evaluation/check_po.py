"""Reconcile PO predictions and paired held-out continuations from immutable records."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
import torch
import torch.nn.functional as F

arm=Path(__file__).resolve().parents[1]
r=arm/"runs"
def read(path):
    return list(map(json.loads,path.read_bytes().splitlines()))
def obj(path):
    return json.loads(path.read_bytes())
def keyed(path):
    items=read(path)
    d={v["name"]:v for v in items}
    assert len(d)==len(items)
    return d

paths={stage:r/stage/"episodes.jsonl" for stage in ("PO00","PO01p","PO01d","PO03","PO04","PO05")}
for stage,p in paths.items():
    assert hashlib.sha256(p.read_bytes()).hexdigest()==obj(p.parent/"summary.json")["artifacts"]["episodes.jsonl"]
data=read(paths["PO01d"])
fit,hold=[[v for v in data if v["split"]==tag] for tag in ("fit","hold")]
groups=[set(keyed(paths["PO01p"])),{v["name"] for v in fit},{v["name"] for v in hold}]
assert tuple(map(len,groups))==(10,120,30) and len(set.union(*groups))==160
w=torch.load(r/"PO02/final.pt",weights_only=True,map_location="cpu")
diag=keyed(paths["PO05"])
out=[]
torch.set_num_threads(1)
for v in hold:
    record=[]
    z=diag[v["name"]]["states"]
    assert len(z)==len(v["states"])
    for s,ex in zip(v["states"],z):
        x=torch.tensor(s["features"])
        def score(i):
            i=str(i)
            act=F.linear(x,w[i+".0.weight"],w[i+".0.bias"]).tanh()
            return F.linear(act,w[i+".2.weight"],w[i+".2.bias"]).item()
        scores=[score(i) for i in range(3)]
        pred=mean(scores)
        use=pred>.025
        assert use==ex["picked_c"] and ex["step"]==s["step"]
        assert ex["committed"]==(s["eight"] if use else s["base"])
        assert s["base"]["moves"]==v["trajectory"]["moves"][s["step"]:]
        assert s["g"]!=s["c"] and int(s["one"]["moves"][0])==int(s["eight"]["moves"][0])==s["c"]
        assert int(s["base"]["moves"][0])==s["g"] and len(s["snapshot_sha256"])==64
        alternatives={**{k:s[k] for k in ("one","eight","base")},**{k:ex[k] for k in ("limited","full","committed")}}
        for a in alternatives.values():
            assert s["step"]+len(a["moves"])==a["terminal_step"] and a["steps"]==len(a["moves"])
            assert a["reward"]==a["success"]-.0005*min(150,a["steps"])
        truth=s["eight"]["reward"]-s["base"]["reward"]
        record.append(dict(use=use,squared=(pred-truth)**2,single_squared=(scores[0]-truth)**2,zero_squared=truth**2,
            heads_differ=use!=(scores[0]>.025),base=s["base"]["success"],
            h1=s["one"]["success"],h8=s["eight"]["success"],diverged=ex["first_divergence"] is not None,
            **{k:ex[k]["reward"]-s["base"]["reward"] for k in ("limited","full","committed")}))
    out.append(record)
def stat(fn,selected=False):
    values=[[fn(v) for v in group if not selected or v["use"]] for group in out]
    keep=[vs for vs in values if vs]
    return {"maps":len(keep),"states":sum(map(len,keep)),"equal_map":mean(mean(vs) for vs in keep)}
decision={k:stat(lambda v:v[k],True) for k in ("committed","limited","full","diverged")}
quality={k:stat(lambda v:v[k]) for k in ("squared","single_squared","zero_squared")}
metric={k:stat(lambda v:v[k]!=v["base"]) for k in ("h1","h8")}
transitions={k:dict(Counter(f"{v['base']}->{v[k]}" for group in out for v in group)) for k in ("h1","h8")}
dev={stage:keyed(paths[stage]) for stage in ("PO00","PO03","PO04")}
archive=keyed(arm.parent/"E-0021/conditional/runs/G05-u12-dev.jsonl")
replayed=keyed(r/"PO06-dev-replay/episodes.jsonl")
assert all(len(a)==100 for a in [archive,replayed,*dev.values()])
for n in archive:
    assert all(archive[n][k]==dev["PO00"][n][k] and replayed[n][k]==dev["PO03"][n][k] for k in ("steps","moves","status"))
contrasts={}
for a,b in (("PO00","PO03"),("PO00","PO04"),("PO04","PO03")):
    states=[(v["success"],dev[b][n]["success"]) for n,v in dev[a].items()]
    contrasts[a+"->"+b]=dict(gain=states.count((0,1)),loss=states.count((1,0)),changed=sum(v["moves"]!=dev[b][n]["moves"] for n,v in dev[a].items()))
result=dict(held_transitions=transitions,disagreement=metric,selected=decision,held_mse=quality,
   opposed_to_head_one=sum(v["heads_differ"] for group in out for v in group),dev=contrasts,full_exact=len(replayed))
with (arm/"evaluation/po-independent.json").open("x",encoding="utf-8") as file:
    json.dump(result,file,indent=2)
print(result)
