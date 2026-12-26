"""Map exact old SHA references to changed inputs. No claims about downstream scores."""
from collections import Counter
import re
from pathlib import Path
from core107 import H,F,G,D,N,Q,MAN,digest,pinned,read,sha,pack,check,bind

def leaves(x,path=""):
    if isinstance(x,dict):
        for k,v in x.items():yield from leaves(v,path+"."+k if path else k)
    elif isinstance(x,list):
        for i,v in enumerate(x):yield from leaves(v,path+"["+str(i)+"]")
    elif isinstance(x,str) and len(x)==64:yield path,x

def find():
    refs={v["weights"]:k+"-"+s for k,entry in MAN["historical"].items() if k in ("W28","A26") for s,v in entry["snapshots"].items()}
    bank={"native_selection":F/"native-exposure/success-inventory.json","native_examples":N/"data.json",
         "achieved_goals":F/"achieved-goals/train.json","goal_examples":Q/"data.json",
         "W28_state":N/"models/warm/state.pt"}
    refs.update({digest(pinned(f)):k for k,f in bank.items()})
    sources={}
    hits=[]
    registry=("registration.json","data-registration.json","training-registration.json","inventory-registration.json","nomination.json","pack-registration.json")
    roots=[x for x in F.iterdir() if x.is_dir() and not re.search("closed|test|owner|validation|official|confirm|final|review|verify|audit",x.name)]
    sets=[p/k for p in roots for k in registry if (p/k).is_file() and (p/k).stat().st_size<=5000000]
    online=sorted((F/"runs").glob("*/*/config.json"))
    for p in sorted(sets)+online:
        key=p.relative_to(F).as_posix()
        raw=p.read_bytes()
        sources[key]=sha(raw)
        for field,h in leaves(read(p)):
            if h in refs:
                hits.append(dict(file=key,field=field,source=refs[h],historical=h,file_sha=sources[key]))
    rows=Counter(r["source"] for r in hits)
    out=dict(checked_by=digest(Path(__file__)),online=len(online),registry_count=len(sets),registry_names=registry,
        scope="E-0103/runs configs and first-level registration files up to 5 MB excluding evaluation, audit, closed and owner folders; exact references only.",
        digest=sha(pack(sources)),references=hits,counts=rows)
    bind(H/"references.json",out)
    return out

def report():
    index=read(H/"references.json")
    data=read(H/"packed.json")["banks"]
    statuses={}
    for step,stage,labels in (("8192","W",["W-old","W-new"]),("24576","A",["A-old-old","A-old-new","A-new-old","A-new-new"])):
        gate=read(H/(stage+"-checked.json"))
        for label in labels:
            b=gate["branches"][label]["budgets"][step]
            statuses[label]=dict(step=int(step),new=digest(H/"frozen"/label/step/"weights.pt"),
                inputs_changed=label not in ("W-old","A-old-old"),different_tensor_count=len(b["changed_tensors"]),
                net=b["parts"]["net"],adam=b["parts"]["adam"],rng=b["parts"]["rng"],key=b["key"])
    changes={
        "W28-8192":statuses["W-new"],"W28_state":statuses["W-new"],"A26-24576":statuses["A-new-new"],
        "native_selection":dict(replacement=digest(pinned(G/"material/confirmed/groups-native.json")),tasks=413),
        "native_examples":data["native-new"],"achieved_goals":dict(replacement=digest(pinned(G/"material/confirmed/groups-relabeled.json")),tasks=1933),
        "goal_examples":data["goal-new"]}
    grouped={}
    for hit in index["references"]:
        check(digest(F/hit["file"])==hit["file_sha"],"Changed registration")
        if hit["source"] not in changes:continue
        family="/".join(hit["file"].split("/")[:2]) if hit["file"].startswith("runs/") else hit["file"].split("/")[0]
        grouped.setdefault(family,[]).append(hit)
    chain=read(pinned(F/"review-20261216/lineage.json"))
    extended=[]
    for dep in chain["training_dependencies"]:
        if dep["source"] not in ("R28","R34","H33","X32"):continue
        check(digest(F/dep["file"])==dep["sha"],"Dependency drift")
        field=read(F/dep["file"])
        for k in dep["field"].split("."):field=field[k]
        check(field==chain["weights"][dep["source"]]["sha256"],"Incorrect teacher")
        extended.append(dep)
    result=dict(script=digest(Path(__file__)),refs=digest(H/"references.json"),measured=changes,
        stage_checkpoints=statuses,origins_of_changed_inputs=grouped,conditional_teachers=extended,
        limit="Entries mark a changed input if switched to the corrected pair; no old reference modified. A registration may use a bank only as a control. No downstream retraining.")
    bind(H/"dependencies.json",result)
    print("Source references",index["counts"],"grouped",len(grouped),"next",len(extended))

if __name__=="__main__":
    import sys
    if sys.argv[1:]==["--scan"]:print(find()["counts"])
    else:report()
