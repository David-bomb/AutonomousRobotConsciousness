"""Greedy measurements on exactly the original E-0018 dev. No training or checkpoint selection."""
from unittest.mock import patch
from core107 import H,N,Q,DONOR,SPLIT,MAN,digest,pinned,serialize,save,read,decode,bind,check


def table(folder,ids):
    results=read(folder/"dev/rides.json")
    check(len(results)==len(ids)==100 and {r["name"] for r in results}==set(ids),"Dev IDs")
    check(all(r["success"]==(r["status"]=="SUCCESS") and r["steps"]==len(r["commands"]) for r in results),"Record")
    return {r["name"]:r for r in results}


def delta(left,right):
    check(left.keys()==right.keys(),"Different maps")
    old={k for k,r in left.items() if r["success"]}
    new={k for k,r in right.items() if r["success"]}
    return dict(before=len(old),after=len(new),both=len(old&new),difference=len(new)-len(old),
                gained=sorted(new-old),lost=sorted(old-new),same_actions=sum(left[k]["commands"]==right[k]["commands"] for k in left))


def measure(torch,course,policy,label,frame,rows):
    from cuda_profile import fingerprint,require_strict
    key,rec,path=frame
    step=rec["step"]
    ids=[r["name"] for r in rows]
    home=H/"frozen"/label/str(step)
    check(rec["closed"] and rec["state"]==digest(path/"state.pt") and rec["budget"]==step,"Wrong checkpoint")
    weights=decode((path/"state.pt").read_bytes())["net"]
    check(fingerprint(weights)==rec["parts"]["net"],"Net")
    bind(home/"binding.json",dict(key=key,step=step,dev=digest(pinned(SPLIT)),components=rec["parts"]))
    file=home/"weights.pt"
    h=save(file,serialize(dict(encoder="cnn",state=dict(weights))))
    net=policy.Navigator().cuda()
    net.load_state_dict(decode(file.read_bytes())["state"])
    check(fingerprint(net.state_dict())==rec["parts"]["net"],"Frozen tensor mismatch")
    net.eval()
    require_strict(torch)
    with torch.inference_mode(),patch.object(course,"note",lambda *a,**kw:None):
        score=course.evaluate(net,rows,home/"dev",file)
    panel=table(home,ids)
    check(sum(v["success"] for v in panel.values())==score["successes"] and
          read(home/"dev/plan.json")==dict(weights=h,ids=ids,greedy=True),"Evaluation")
    check(fingerprint(net.state_dict())==rec["parts"]["net"],"Model changed")
    old=MAN["historical"]["W28" if label.startswith("W") else "A26"]["snapshots"][str(step)]
    archive=(N/"models/warm" if label.startswith("W") else Q/"achieved-more/models/warm")/str(step)
    pinned(archive/"dev/rides.json")
    historical=table(archive,ids)
    check(sum(v["success"] for v in historical.values())==old["dev"],"Old dev summary")
    out=dict(step=step,head=key,net=rec["parts"]["net"],weights=h,dev=digest(home/"dev/rides.json"),
         successes=score["successes"],status=score["status"],commands=sum(v["steps"] for v in panel.values()),
         vs_historical=delta(historical,panel),vs_D25=delta(table(DONOR,ids),panel))
    return out,panel


def contrasts(stage,panels,ids):
    pairs={}
    if stage=="W":
        arms=[("native","W-old","W-new")]
    else:
        arms=[("goal_on_old","A-old-old","A-old-new"),("goal_on_new","A-new-old","A-new-new"),
              ("native_at_old","A-old-old","A-new-old"),("native_at_new","A-old-new","A-new-new"),
              ("both","A-old-old","A-new-new")]
        for label in panels:
            w="W-"+label.split("-")[1]
            pairs["from_"+label]=delta(table(H/"frozen"/w/"8192",ids),panels[label])
    for key,l,r in arms:pairs[key]=delta(panels[l],panels[r])
    if stage=="A":
        pairs["interaction"]=pairs["goal_on_new"]["difference"]-pairs["goal_on_old"]["difference"]
    return pairs
