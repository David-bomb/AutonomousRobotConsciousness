"""Matched forecasts on independent training geometries and paired complete physical transfer."""
from collections import Counter,defaultdict
from itertools import combinations
import json
import math
import sys
import numpy as np
from contact_banks import HERE,rows,put,sha
from contact_audit import Board,full_replay

def first(trip):
    if not trip["first"]:return dict(kind="none",step=trip["steps"],position=None,stock=None,endpoint=trip["outcome"])
    k=min(trip["first"],key=lambda t:trip["first"][t]["step"]);r=trip["first"][k]
    return dict(kind=k,position=r["position"],step=r["step"],stock=r["health"] if k=="F" else r["fuel"],endpoint=trip["outcome"])

def change(a,b):
    if a["kind"]!=b["kind"]:return "type "+a["kind"]+" to "+b["kind"]
    if a["kind"]=="none":return "no contact on either trip"
    if a["position"]!=b["position"]:return "same type different address"
    if a["step"]<b["step"]:return "same address later"
    if a["step"]>b["step"]:return "same address earlier"
    return "identical first contact"

def physical(splits):
    arms={};pairs={};cases=[];sumsteps=0;count=0;per=[]
    for split in splits:
        for row in rows(split):
            b=Board(row);path=HERE/split/(row["name"]+".json");rec=json.loads(path.read_bytes());trips=rec["arms"]
            assert row["geometry"]==rec["geometry"];count+=1
            for k,t in trips.items():
                ran=full_replay(b,bytes.fromhex(t["actions"]));assert all(ran[u]==t[u] for u in ran),(row["name"],k)
                arrival=first(t)
                if arrival["kind"]=="F":assert arrival["stock"]==row["health"]-arrival["step"]//2
                if arrival["kind"]=="R":assert arrival["stock"]==row["fuel"]-arrival["step"]
                total=arms.setdefault(k,dict(outcomes=Counter(),first_kind=Counter(),tier_wins=Counter(),changes=0,after=0,steps=0,first_actual_steps=[]))
                total["outcomes"][t["outcome"]]+=1;total["first_kind"][first(t)["kind"]]+=1
                total["tier_wins"][row["tier"]]+=int(t["outcome"]=="SUCCESS")
                total["changes"]+=len(t["first_changes"]);total["after"]+=t["post_score_equality"];total["steps"]+=t["steps"];sumsteps+=t["steps"]
                if first(t)["kind"]!="none":total["first_actual_steps"].append(first(t)["step"])
            singles={k:[t["outcome"],first(t)] for k,t in trips.items()};per.append(dict(name=row["name"],geometry=row["geometry"],tier=row["tier"],arms=singles))
            for base in ("wave9","gradient","older-nearest","type-only","time-only","sparse-terminal"):
                for target in (trips.keys() if base=="wave9" else ("contact",)):
                    if base==target:continue
                    a=trips[base];c=trips[target];af,cf=first(a),first(c)
                    tag="gain" if a["outcome"]!="SUCCESS" and c["outcome"]=="SUCCESS" else "loss" if a["outcome"]=="SUCCESS" and c["outcome"]!="SUCCESS" else "both_success" if a["outcome"]=="SUCCESS" else "both_failure"
                    P=pairs.setdefault(base+" -> "+target,dict(gain=[],loss=[],both_success=0,both_failure=0,contact_changes={},
                        duration_when_same_type={},stock_when_same_type={},different_actions=0))
                    delta=change(af,cf);P["contact_changes"].setdefault(delta,Counter())[tag]+=1
                    if af["kind"]==cf["kind"] and cf["stock"] is not None:
                        timing="earlier" if cf["step"]<af["step"] else "later" if cf["step"]>af["step"] else "same"
                        reserve="more" if cf["stock"]>af["stock"] else "less" if cf["stock"]<af["stock"] else "same"
                        P["duration_when_same_type"].setdefault(timing,Counter())[tag]+=1
                        P["stock_when_same_type"].setdefault(reserve,Counter())[tag]+=1
                    if tag in ("gain","loss"):P[tag].append(row["name"])
                    else:P[tag]+=1
                    aseq=bytes.fromhex(a["actions"]);cseq=bytes.fromhex(c["actions"])
                    if aseq==cseq:continue
                    P["different_actions"]+=1
                    if target!="contact" or (base not in ("wave9","older-nearest","gradient")):continue
                    idx=next(i for i,(u,v) in enumerate(zip(aseq,cseq)) if u!=v);state=b.origin()
                    for move in aseq[:idx]:
                        state,contact_seen,status=b.go(state,move)
                        assert not contact_seen and status=="RUNNING"
                    p,f,h,t=state
                    cases.append(dict(name=row["name"],geometry=row["geometry"],split=split,comparator=base,
                        result=tag,contact_change=delta,first_action_difference=dict(step=t,position=b.pos(p),fuel=f,health=h,
                            reference=aseq[idx],contact=cseq[idx]),baseline_first=af,contact_first=cf,baseline_outcome=a["outcome"],
                        contact_outcome=c["outcome"],first_steps_delta=cf["step"]-af["step"] if af["kind"]!="none" and cf["kind"]!="none" else None,
                        second_stock_delta=cf["stock"]-af["stock"] if af["kind"]==cf["kind"] and cf["stock"] is not None else None))
    for v in arms.values():
        vals=v.pop("first_actual_steps")
        v["mean_to_contact"]=float(np.mean(vals)) if vals else None
    for p in pairs.values():
        g,l=len(p["gain"]),len(p["loss"]);n=g+l
        p["exact_mcnemar"]=min(1.,2.*sum(math.comb(n,i) for i in range(min(g,l)+1))/(2**n))
    return dict(n=count,physical_actions_independently_replayed=sumsteps,arms=arms,paired=pairs,cases=cases,episodes=per)

def forecasts():
    import torch
    import contact_policy as pol
    from fit_contact import extract
    from contact_data import level
    from maze.environment import Environment
    torch.set_num_threads(1);d=extract("validation");m=d["m"];actual=d["y"];frozen=json.loads((HERE/"freeze.json").read_bytes())
    def predict(label):
        ctrl=pol.load((HERE/frozen["arms"][label]["file"]).read_bytes());records=[]
        with torch.inference_mode():
            for start in range(0,len(m),128):
                x=torch.from_numpy(d["x"][start:start+128].astype(np.float32));mask=torch.from_numpy(m[start:start+128])
                out=[]
                for model in ctrl.models:
                    u=model(x,mask)
                    out.append(torch.cat([u[:,:,:6].softmax(-1),u[:,:,6:10].softmax(-1),u[:,:,10:14],u[:,:,14:20].sigmoid(),
                                u[:,:,20:26].reshape(len(x),8,2,3).softmax(-1).reshape(len(x),8,6),u[:,:,26:28]],2).numpy())
                records.append(np.stack(out,1))
        return np.concatenate(records),ctrl.config
    co,cfg=predict("contact");gr,gcfg=predict("gradient");o=co.mean(1);ii,jj=np.nonzero(m);types=actual[ii,jj,0].astype(int)
    contact=types<2;take=o[ii,jj];t=actual[ii,jj]
    stored_q=[];plain=[];active=[];bank={r["geometry"]:r for r in rows("validation")}
    for path in sorted((HERE/"branches").glob("validation-*.json")):
        with np.load(path.with_suffix(".npz")) as zz:stored_q.append(zz["q"].astype(np.float32))
        for case in json.loads(path.read_bytes())["maps"]:
            e=Environment(level(bank[case["geometry"]]),health_period=2);prefix=bytes.fromhex(case["wave9_to_first"])
            for s in case["states"]:
                while e.steps<s["step"]:e.step(pol.MOVES[prefix[e.steps]])
                assert list(e.position)==s["position"] and not(e.refuels or e.repairs)
                active.append(bool(pol.ancestor.margin.previous.active(e.view)))
                arr=np.zeros((8,2),np.float32)
                for ak,r in s["actions"].items():
                    arr[int(ak)]=[r["length"],(r["nonrenewed"] or 0)*(2 if r["kind"]=="F" else 1)]
                plain.append(arr)
    raw=np.asarray(plain)[ii,jj];stored_q=np.concatenate(stored_q)
    def mean(v):return float(np.mean(v))
    def outcomes(mask):
        u=t[mask];p=take[mask];cc=u[:,0]<2
        return dict(n=len(u),first_outcome_accuracy=mean(p[:,:6].argmax(1)==u[:,0]),
            actual_site_accuracy=mean(p[cc,6:10].argmax(1)==u[cc,1]) if cc.any() else None,
            actual_time_mae=mean(abs(np.expm1(2*p[:,10].clip(0,3))-raw[mask,0])),
            contact_time_mae=mean(abs(np.expm1(2*p[cc,10].clip(0,3))-raw[mask,0][cc])) if cc.any() else None,
            nonrenewed_stock_mae_ticks=mean(abs(35*p[cc,11]-raw[mask,1][cc])) if cc.any() else None,
            viability_brier=mean((p[:,14]-u[:,6])**2),viability_accuracy=mean((p[:,14]>=.5)==u[:,6]))
    by={}
    for name in dict.fromkeys(d["names"]):
        sub=d["names"][ii]==name
        if sub.any():by[str(name)]=outcomes(sub)
    matrix=np.zeros((6,6),int);np.add.at(matrix,(types,take[:,:6].argmax(1)),1)
    bins=[]
    for j in range(10):
        s=(take[:,14]>=j/10)&(take[:,14]<((j+1)/10 if j<9 else 1.01))
        if s.any():bins.append(dict(bin=j,n=int(s.sum()),mean_confidence=mean(take[s,14]),observed=mean(t[s,6])))
    choice=defaultdict(Counter);pairs=Counter();predicted=[]
    for n in range(len(m)):
        x=d["x"][n];near=x[:,289:295].reshape(8,2,3).astype(np.float32);order=float(x[0,277])
        valid=m[n];q=stored_q[n].copy();old=int(d["own"][n])
        if int(q.argmax())!=old:q[old]=np.nextafter(q.max(),np.float32(np.inf))
        pr=x[:,285].astype(bool)&valid
        cand=int(pol.adjust(None,(None,None),(co[n],valid,pr,q,near,order),cfg).argmax())
        grad=int(pol.adjust(None,(None,None),(gr[n],valid,pr,q,near,order),gcfg).argmax())
        same_sign=int(pol.adjust(None,(None,None),(co[n],valid,pr,q,near,order),["gradient",*cfg[1:]]).argmax())
        if not active[n]:cand=grad=same_sign=old
        for k,a in (("W9",old),("contact",cand),("gradient",grad),("same-contact-weights-gradient-output",same_sign)):
            y=actual[n,a];v=choice[k];v["forks"]+=1;v["viable"]+=int(y[6]);v["contact"]+=int(y[0]<2)
            v["relative_to_W9_changed"]+=int(a!=old);v["utility_gain_vs_W9"]+=float(y[12]-actual[n,old,12])
            v["viable_gain_vs_W9"]+=int(y[6]>actual[n,old,6]);v["viable_loss_vs_W9"]+=int(y[6]<actual[n,old,6])
        for a,b in combinations(np.flatnonzero(valid),2):
            if actual[n,a,1]<0 or actual[n,a,1]!=actual[n,b,1]:continue
            la,lb=np.expm1(2*actual[n,[a,b],2])
            if abs(la-lb)<1.9:continue
            pairs["same_site_different_time_pairs"]+=1
            pairs["correct_time_order"]+=int((o[n,a,10]<o[n,b,10])==(la<lb))
        predicted.append([old,cand,grad,same_sign])
    f=HERE/"validation-forecasts.npz"
    if not f.exists():np.savez_compressed(f,map=d["names"],step=d["times"],mask=m,truth=actual,contact=co.astype(np.float16),
                                          gradient=gr.astype(np.float16),chosen=np.array(predicted,np.uint8))
    by_kind={name:outcomes(types==j) for j,name in enumerate(("F","R","SUCCESS","EMPTY","BROKEN","LIMIT")) if np.any(types==j)}
    put(HERE/"validation-forecasts.json",dict(summary=outcomes(np.ones(len(t),bool)),by_realised_first_kind=by_kind,geometry=by,confusion=matrix.tolist(),
        viability_bins=bins,pairwise_time=pairs,ordinary_choices=choice,ordinary_active_forks=sum(active),raw_sha256=sha(f),
        forecast_precision="Recorded public tensors and wave9 scores use float16. Closed-loop physical evaluation uses float32/full native scores."))

if __name__=="__main__":
    for cmd in sys.argv[1:]:
        if cmd=="forecasts":forecasts()
        elif cmd=="totals":
            for name,splits in (("hold-1",["hold-1"]),("hold-2",["hold-2"]),("combined",["hold-1","hold-2"])):
                put(HERE/(name+"-physical.json"),physical(splits))
