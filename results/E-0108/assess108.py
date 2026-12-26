"""Greedy scores and unselected paired dev changes. No train path invoked."""
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
from core108 import (I,F,D,BR,STEPS,ARMS,DEV,MARK,ARCH,SEED,MAN,engine,read,digest,sha,pack,pinned,check,normalize,
    Store,bind,decode,parts,config,fingerprint,encode,put,require_strict,parent)
from train108 import TR,registration,LABELS
from check108 import pairing,archived
import json

def table(root,ids,pin=False):
    for k in ("dev/plan.json","dev/rides.json","weights.pt"):
        if pin:pinned(root/k)
    plan=read(root/"dev/plan.json")
    check(plan==dict(greedy=True,weights=digest(root/"weights.pt"),ids=ids),"Dev contract "+str(root))
    rides=read(root/"dev/rides.json")
    check(len(rides)==len(ids)==100 and {r["name"] for r in rides}==set(ids) and
        all(r["steps"]==len(r["commands"]) and r["success"]==(r["status"]=="SUCCESS") for r in rides),"Dev records")
    return {r["name"]:r for r in rides}

def delta(a,b):
    check(a.keys()==b.keys(),"Maps")
    old={k for k,r in a.items() if r["success"]}
    new={k for k,r in b.items() if r["success"]}
    return dict(before=len(old),after=len(new),both=len(old&new),difference=len(new)-len(old),
        gained=sorted(new-old),lost=sorted(old-new),same_actions=sum(a[k]["commands"]==b[k]["commands"] for k in a))

def measure(e,key,item,rows,ids):
    f=I/item["path"]
    r=read(f/"receipt.json")
    check(digest(f/"receipt.json")==item["key"]==(f/"COMMIT").read_text() and r["closed"] and
        item["parts"]==r["parts"] and r["file"]==item["state"] and r["registration"]==digest(TR),"Checkpoint")
    st=decode((f/"state.pt").read_bytes(),r)
    out=I/"frozen"/key/str(r["budget"])
    check(key==r["branch"] and item["end"]==r["end"],"Budget")
    bind(out/"binding.json",dict(key=item["key"],dev=digest(pinned(DEV)),end=r["end"],components=r["parts"],budget=r["budget"]))
    file=out/"weights.pt"
    payload=encode(dict(encoder="cnn",state=dict(st["net"])))
    if not file.exists():put(file,payload)
    net=e.model().cuda()
    net.load_state_dict(e.torch.load(file,map_location="cuda",weights_only=True)["state"])
    check(fingerprint(net.state_dict())==r["parts"]["net"],"Weight export")
    net.eval()
    require_strict(e.torch)
    with e.torch.inference_mode(),patch.object(e.course,"note",lambda *a,**kw:None):
        score=e.course.evaluate(net,rows,out/"dev",file)
    panel=table(out,ids)
    check(sum(v["success"] for v in panel.values())==score["successes"] and fingerprint(net.state_dict())==r["parts"]["net"],"Evaluation")
    return panel,dict(successes=score["successes"],status=score["status"],commands=sum(v["steps"] for v in panel.values()),
       rides=digest(out/"dev/rides.json"),weights=digest(file),net=r["parts"]["net"],key=item["key"])

def main():
    e=engine(True)
    check(TR.read_bytes()==pack(registration()),"Plan")
    rows=e.course.assess_rows("dev")
    ids=[r["name"] for r in rows]
    check(len(set(ids))==100 and ids==[json.loads(x)["name"] for x in pinned(DEV).read_bytes().splitlines()],"E-0018 dev order")
    results={}
    for tag in BR:
        inputs={}
        verified={}
        training={}
        for arm in ARMS:
            key=tag+"-"+arm
            verified[arm]=v=read(I/"verified"/(key+".json"))
            check(v["source"]==digest(I/"check108.py") and v["registration"]==digest(TR) and v["label"]==key,"Preflight")
            inputs[arm]=table(parent(tag,arm),ids,True)
            log=Store(I/"runs"/key/"generations",key,digest(TR),STEPS[tag])
            head=log.recover()
            check(not log.rejected and head.key==read(I/"runs"/key/"closed.json")["key"]==v["points"]["131072"]["key"],"Chain")
            training[arm]=[json.loads(x) for f in log.frames for x in (f.folder/"groups.jsonl").read_bytes().splitlines()]
        for k in ("adam","rng","queue","history","counters"):
            check(len(set(a["initial"]["components"][k] for a in verified.values()))==1,"Initial state "+k)
        points={}
        for b in STEPS[tag]:
            base=table(BR[tag]/str(b),ids,True)
            baseline=sum(r["success"] for r in base.values())
            check(baseline==MAN["runs"][tag]["snapshots"][str(b)]["dev"],"Historical result")
            panels={}
            scores={}
            cuts={}
            for arm in ARMS:
                v=verified[arm]["points"][str(b)]
                p,s=measure(e,tag+"-"+arm,v,rows,ids)
                panels[arm]=p
                scores[arm]=dict(**s,vs_history=delta(base,p),vs_parent=delta(inputs[arm],p))
                cuts[arm]=training[arm][:v["end"]["groups"]]
                print(tag,b,arm,baseline,s["successes"],len(scores[arm]["vs_history"]["gained"]),len(scores[arm]["vs_history"]["lost"]),flush=True)
            pairs={}
            for l,r in combinations(ARMS,2):
                pairs[l+"_to_"+r]=dict(dev=delta(panels[l],panels[r]),common_prefix_diagnostic=pairing(cuts[l],cuts[r]))
            points[b]=dict(historical=baseline,scores=scores,pairs=pairs)
        results[tag]=points
    bind(I/"dev.json",dict(source=digest(Path(__file__)),registration=digest(TR),dataset=digest(DEV),ids=ids,results=results))
if __name__=="__main__":main()
