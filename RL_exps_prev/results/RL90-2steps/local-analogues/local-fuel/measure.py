import json,sys,time
from collections import Counter,defaultdict
import numpy as np
from common import HERE,rows,restore,read,write,sha
from controller import fields,selected
from analogs import MODES,loaded
THRESHOLDS=(.10,.20,.30)
def predict(stage):
    loaded();rec=[];start=time.perf_counter()
    for row in rows(stage):
        entry=read(HERE/("prefixes-"+stage)/(row["name"]+".json"))
        dest=HERE/("predictions-"+stage)/(row["name"]+".json")
        if not dest.exists():
            items=[]
            for e in entry["events"]:
                v=restore(e["view"]);old=tuple(e["old"]);z=fields(v,old)
                assert z is not None;items.append(z)
            write(dest,dict(geo=entry["geo"],events=items))
        rec.append([row["name"],sha(dest)])
    write(HERE/(stage+"-inference.json"),dict(records=rec,seconds=time.perf_counter()-start))
    print("predictions",stage,len(rec),flush=True)
def bundles(stages):
    out=[]
    for stage in stages:
        for row in rows(stage):
            rec=read(HERE/("prefixes-"+stage)/(row["name"]+".json"));p=read(HERE/("predictions-"+stage)/(row["name"]+".json"))
            assert p["geo"]==rec["geo"]==row["geometry"] and len(p["events"])==len(rec["events"])
            out.append((row["geometry"],row["name"],list(zip(rec["events"],p["events"]))))
    return out
def metric(bs,mode,threshold):
    c=Counter();which=[];losses=[]
    for geom,name,events in bs:
        c["maps"]+=1;c["presented"]+=bool(events);maploss=[];picked=None;support=False
        for e,z in events:
            y=np.array([a in e["decreasing"] for a in range(8)]);legal=np.array(e["legal"])
            f=z["methods"]["full" if mode in ("w9","grammar","turn") else mode]
            mask=np.array(z["possible"]);has=f["stats"][2]>=12 and mask.any();support|=has
            p=np.array(z["grammar"] if mode=="grammar" else z["turn"] if mode=="turn" else f["p"])
            own=e["own"];act=own
            if mode in ("grammar","turn"):
                if mask.any():act=int(np.where(mask,p,-100).argmax())
            elif mode!="w9":act=selected(z,own,mode,threshold)
            c["opportunities"]+=1;c["correct_actions"]+=int(y[act]);c["w9_correct_actions"]+=int(y[own]);c["supported_opportunities"]+=has
            if has:
                difference=(p[legal]-y[legal])**2
                maploss.append(float(difference.mean()))
            if act!=own and picked is None:
                d=int(y[act])-int(y[own]);picked=dict(geo=geom,name=name,step=e["step"],prefix=e["prefix"],old=e["old"],own=own,alternative=act,
                   decrease=e["decreasing"],gain=d,slack=e["slack"],candidates=f["stats"],values=[float(p[own]),float(p[act])])
        c["supported_maps"]+=support
        if maploss:losses.append(float(np.mean(maploss)))
        if picked is not None:
            c["changed"]+=1;delta=picked["gain"];c["rescues"]+=delta>0;c["losses"]+=delta<0
            if picked["slack"]<=1:c["urgent_rescues"]+=delta>0;c["urgent_losses"]+=delta<0
            which.append(picked)
    c["net"]=c["rescues"]-c["losses"];c["urgent_net"]=c["urgent_rescues"]-c["urgent_losses"]
    return dict(counts=c,coverage=c["supported_maps"]/max(1,c["presented"]),brier=float(np.mean(losses)) if losses and mode!="w9" else None,changed=which)
def select():
    bs=bundles(("bank-104","bank-105"));measures={str(t):metric(bs,"full",t) for t in THRESHOLDS}
    threshold=max(THRESHOLDS,key=lambda t:(measures[str(t)]["counts"]["net"],-measures[str(t)]["counts"]["losses"],t))
    write(HERE/"selection.json",measures)
    write(HERE/"choice.json",dict(threshold=threshold,plan=sha(HERE/"plan.md"),code=sha(HERE/"core-freeze.json"),selection_sha=sha(HERE/"selection.json"),
            index=read(HERE/"index-build.json")["sha"],banks={s:read(HERE/(s+"-inference.json"))["records"] for s in ("bank-104","bank-105")}))
    print("locked",threshold,{k:v["counts"] for k,v in measures.items()},flush=True)
def validate():
    threshold=read(HERE/"choice.json")["threshold"];stages=["bank-"+str(i) for i in range(106,110)];bs=bundles(stages)
    res={m:metric(bs,m,threshold) for m in (*MODES,"w9","grammar","turn")};full=res["full"];c=full["counts"]
    # The two identical candidate universes differ only in the ordering cost.
    for _,_,events in bs:
        for _,z in events:assert (z["methods"]["full"]["stats"][2]>=12)==(z["methods"]["window"]["stats"][2]>=12)
    improvement=res["window"]["brier"]-full["brier"]
    gates=dict(geometries=c["supported_maps"]>=30,coverage=full["coverage"]>=.35,changed=c["changed"]>=10,
               rescues=c["rescues"]>=5,net=c["net"]>=4,urgent=c["urgent_net"]>=0,brier=improvement>=.002)
    obj=dict(methods=res,gates=gates,qualified=all(gates.values()),ring_improvement=improvement,threshold=threshold,choice_sha=sha(HERE/"choice.json"))
    write(HERE/"validation.json",obj);print("independent",c,improvement,gates,flush=True)
if __name__=="__main__":
    if sys.argv[1]=="select":select()
    elif sys.argv[1]=="validate":validate()
    else:
        for s in sys.argv[1:]:predict(s)
