"""Frozen-only identity diagnostics and physical-replay analysis. Privileged arms are separately named."""
from collections import Counter,defaultdict
import json
import math
import sys
import time
import numpy as np
import torch
import station_policy as pol
from station_banks import HERE,rows,put,sha
from station_trials import journal,paired
from witness_data import Hidden,level
from maze.environment import Environment,Status
from maze.grid import wave

def replay(row,trip):
    """Hand replay joint axis/diagonal wall checks, phase, services, terminal priority and counters."""
    grid=row["grid"];w=len(grid[0]);h=len(grid)
    def clear(x,y):return 0<=x<w and 0<=y<h and grid[y][x]!="#"
    y,x=divmod("".join(grid).index("A"),w);fuel=row["fuel"];health=row["health"]
    seen={};hits=Counter();status="RUNNING";actions=bytes.fromhex(trip["actions"])
    offsets=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
    for step,a in enumerate(actions,1):
        assert status=="RUNNING";dx,dy=offsets[a]
        moved=clear(x+dx,y+dy) and (not dx or not dy or clear(x+dx,y) and clear(x,y+dy))
        if moved:x+=dx;y+=dy
        fuel-=1;health-=int(step%2==0);kind=grid[y][x]
        if moved and kind in "FR":
            if kind=="F":fuel=100
            else:health=100
            hits[kind]+=1;seen.setdefault(kind,dict(step=step,fuel=fuel,health=health,position=[x,y]))
        status="SUCCESS" if kind=="B" else "EMPTY" if fuel==0 else "BROKEN" if health==0 else "LIMIT" if step==8*w*h else "RUNNING"
    assert status!="RUNNING" and (status,len(actions),seen,hits["F"],hits["R"],[x,y,fuel,health])==(
        trip["outcome"],trip["steps"],trip["first"],trip["refuels"],trip["repairs"],trip["terminal"])

def first(trip):return min(trip["first"],key=lambda k:trip["first"][k]["step"],default="none")

def gold(row,h,t):
    assert t["id"]==row["name"] and (t["first_type"]=="R")==bool(h.order)
    f,r=(t["second"],t["first"]) if h.order else (t["first"],t["second"])
    f=int(np.flatnonzero(h.points==f[1]*h.w+f[0])[0]);r=int(np.flatnonzero(h.points==r[1]*h.w+r[0])[0])
    assert f<2<=r
    k=4*h.order+2*f+r-2
    assert h.compat[k] and h.distances_only[k]
    return f,r,k

def add_metric(count,name,ok,mask=None):
    a=np.asarray(ok,dtype=bool)
    if mask is not None:a=a[mask]
    entry=count.setdefault(name,[0,0]);entry[0]+=int(a.sum());entry[1]+=int(a.size)

def grade(count,row,h,e,pair,ids,models,tag,chosen):
    f,r,k=ids;v=e.view;p=e.position[0]+h.w*e.position[1]
    actual,nearest,_,_=h.targets(e)
    role,concrete,common,_,mask=pol.predict(models["specific"],v,pair)
    assert np.array_equal(mask,h.next[p]>=0)
    _,_,base_near,_,_=pol.predict(models["nearest"],v,pair)
    pos=np.unravel_index(role.argmax(),role.shape);fid=role.sum((0,2));rid=role.sum((0,1))
    add_metric(count,tag+"exact_pair_order",int(role.argmax())==k)
    add_metric(count,tag+"identities",int(role.sum(0).argmax())==k%4)
    add_metric(count,tag+"order",int(role.sum((1,2)).argmax())==h.order)
    add_metric(count,tag+"allowed_pair",h.compat[role.argmax()])
    add_metric(count,tag+"id_F",fid.argmax()==f);add_metric(count,tag+"id_R",rid.argmax()==r-2)
    cp=concrete.argmax(-1)
    add_metric(count,tag+"all_four_concrete_direction",cp==actual,np.broadcast_to(mask[:,None],actual.shape))
    for j,(kind,idx,prior) in enumerate((("F",f,fid),("R",r,rid))):
        posterior=np.einsum("i,aic->ac",prior,concrete[:,2*j:2*j+2])
        guide=posterior.argmax(-1)
        truth=actual[:,idx];near=base_near[:,j].argmax(-1);same=(nearest[:,j]==truth)
        add_metric(count,tag+kind+"_specific_on_witness",guide==truth,mask)
        add_metric(count,tag+kind+"_nearest_on_witness",near==truth,mask)
        add_metric(count,tag+kind+"_nearest_on_nearest",near==nearest[:,j],mask)
        add_metric(count,tag+kind+"_same_specific_net_nearest_on_witness",common[:,j].argmax(-1)==truth,mask)
        add_metric(count,tag+kind+"_truth_different",~same,mask)
        add_metric(count,tag+kind+"_specific_disputed",guide==truth,mask&~same)
        add_metric(count,tag+kind+"_nearest_disputed",near==truth,mask&~same)
        farther=bool(h.d[idx,p]>h.d[2*j:2*j+2,p].min())
        add_metric(count,tag+kind+"_witness_farther",farther)
        best_specific=int(np.where(mask,posterior[:,0]-.2*posterior[:,2],-100.).argmax())
        best_nearest=int(np.where(mask,base_near[:,j,0]-.2*base_near[:,j,2],-100.).argmax())
        add_metric(count,tag+kind+"_best_specific_decreases",truth[best_specific]==0)
        add_metric(count,tag+kind+"_best_nearest_decreases",truth[best_nearest]==0)
        if farther:
            add_metric(count,tag+kind+"_specific_farther",guide==truth,mask)
            add_metric(count,tag+kind+"_nearest_farther",near==truth,mask)
            add_metric(count,tag+kind+"_best_specific_decreases_farther",truth[best_specific]==0)
            add_metric(count,tag+kind+"_best_nearest_decreases_farther",truth[best_nearest]==0)
            add_metric(count,tag+kind+"_actual_move_decreases_farther",truth[chosen]==0 and mask[chosen])
    return dict(step=e.steps,position=list(e.position),stock=[v.fuel,v.health],readings=[v.fuel_distance,v.repair_distance],
                previous=list(pair),action=chosen,legal=mask.astype(int).tolist(),role=np.round(role.ravel(),5).tolist(),
                concrete_true_class=actual.tolist(),concrete_predicted_class=cp.tolist(),
                nearest_true_class=nearest.tolist(),nearest_predicted_class=base_near.argmax(-1).tolist(),
                concrete_F_predicted_class=np.einsum("i,aic->ac",fid,concrete[:,:2]).argmax(-1).tolist(),
                concrete_R_predicted_class=np.einsum("i,aic->ac",rid,concrete[:,2:]).argmax(-1).tolist())

def trip_diag(row,t,arms,models):
    lvl=level(row);h=Hidden(row);f,r,k=ids=gold(row,h,t)
    # Independent simulator-library BFS checks the offline reference using its own diagonal wall logic.
    for j,sp in enumerate(h.points):
        start=(int(sp)%h.w,int(sp)//h.w)
        d=np.full(h.d.shape[1],9999,np.int16)
        for (x,y),dist,_ in wave(lvl.grid,(start,)):d[y*h.w+x]=dist
        assert np.array_equal(d,h.d[j])
    for trip in arms.values():replay(row,trip)
    e=Environment(lvl,health_period=2);pair=(None,None);count={};diary=[]
    for action in bytes.fromhex(arms["specific"]["actions"]):
        if e.refuels or e.repairs:break
        v=e.view
        if e.steps==0:grade(count,row,h,e,pair,ids,models,"initial.",action)
        diary.append(grade(count,row,h,e,pair,ids,models,"trajectory.",action))
        add_metric(count,"trajectory.policy_enabled",pol.margin.previous.active(v))
        if e.steps==0:
            role=pol.predict(models["specific"],v,pair)[0]
            _,_,_,cost=h.targets(e)
            def length(a):
                shortest=int(a.min());return shortest if shortest<9999 else None
            initial=dict(role=np.round(role.ravel(),6).tolist(),nearest_F=int(h.d[:2,h.initial[0]].min()),
                         nearest_R=int(h.d[2:,h.initial[0]].min()),exact_F=int(h.d[f,h.initial[0]]),exact_R=int(h.d[r,h.initial[0]]),
                         shortest_complete_F=length(cost[:,:2]),shortest_complete_R=length(cost[:,2:4]))
        pair=(v.fuel_distance,v.repair_distance);e.step(pol.MOVES[action])
    # These explicitly privileged counterfactuals are separate from every deployable trial.
    priv={}
    for label,fixed,force_f in (("oracle-nearest-type",False,False),("oracle-specific-type",True,False),
                                ("oracle-nearest-F",False,True),("oracle-specific-F",True,True)):
        def propose(v,pair):
            p=v.position[0]+h.w*v.position[1];old=pol.reference(v,pair)
            # journal supplies an ordinary view only, including public contact history detectable by observed route;
            # child decision switches permanently after actual first arrival, recorded via the next view.
            if state[0] or p in h.points:
                state[0]=True;return old
            if fixed:
                dest=f if force_f or not h.order else r;score=h.d[dest]
            else:
                group=0 if force_f else 2*h.order;score=h.d[group:group+2].min(0)
            nb=h.next[p];ok=(nb>=0)&(score[nb.clip(0)]<score[p])
            if not ok.any():return old
            # Resolve shortest-path ties identically in both oracle controls using stock wave9 scores.
            return np.where(ok,old,-1e12)
        state=[False];priv[label]=journal(lvl,False,propose)
        replay(row,priv[label])
    return dict(name=row["name"],geometry=row["geometry"],tier=row["tier"],order=t["first_type"],gold=k,
          compatible=np.flatnonzero(h.compat).tolist(),distances_only=np.flatnonzero(h.distances_only).tolist(),
          gold_first=t["first"],gold_second=t["second"],initial=initial,metrics=count,early_action_predictions=diary,privileged=priv)

def public_f_only(lvl,models,configs):
    results={}
    for label,family in (("nearest-F","nearest"),("specific-F","specific"),("matched-nearest-F","specific")):
        c=list(configs[family]);c[3]=1000.;c[6]=0.
        if label=="matched-nearest-F":c[0]="nearest";c[5]=0.
        ctrl=pol.Controller(models[family],c)
        results[label]=journal(lvl,False,lambda view,pair:ctrl.scores(view))
    return results

def register_f():
    put(HERE/"forced-F-design.json",dict(main_controllers="Original pick-design registration is unchanged.",
        public_only=["nearest-F","specific-F","matched-nearest-F"],privileged=["oracle-nearest-F","oracle-specific-F"],
        change="On a copy of each pre-registered winning family set first-type fuel bias to 1000 and old-order preference to 0. Matched-nearest-F also replaces exact directions with nearest in same weights. Keep gate, physics and stock fallback. No additional fitting or picking.",
        purpose="Separately estimate classifying progress toward a concrete F versus the nearest F, even on originally R-first starts.",
        script_sha256=sha(HERE/"witness_diagnostics.py")))

def run(split):
    assert (HERE/"freeze.json").is_file();start=time.monotonic()
    assert json.loads((HERE/"forced-F-design.json").read_bytes())["script_sha256"]==sha(HERE/"witness_diagnostics.py")
    controllers={k:pol.load((HERE/("frozen.pt" if k=="specific" else "nearest-frozen.pt")).read_bytes()) for k in ("specific","nearest")}
    models={k:c.net for k,c in controllers.items()};configs={k:c.cfg for k,c in controllers.items()}
    rr=rows(split);truth=json.loads((HERE/(split+"-generator-truth.json")).read_bytes())
    dest=HERE/(split+"-diagnostics");dest.mkdir(exist_ok=True)
    for i,(row,t) in enumerate(zip(rr,truth,strict=True),1):
        path=dest/(row["name"]+".json")
        if path.exists():continue
        raw=json.loads((HERE/split/(row["name"]+".json")).read_bytes())
        assert row["geometry"]==raw["geometry"] and raw["name"]==row["name"]
        supplement=public_f_only(level(row),models,configs)
        diag=trip_diag(row,t,{**raw["arms"],**supplement},models)
        put(path,{**diag,"supplemental_public":supplement})
        for f in (pol.features,pol.reference,pol.margin.observation,pol.margin.previous.inputs,pol.margin.previous.baseline):f.cache_clear()
        if i==1 or i%20==0:print("diagnostics",split,i,round(time.monotonic()-start,1),flush=True)

def summarize(splits):
    metrics={};outcomes={};ids={};counts=Counter();physical_cost=Counter();pairstats={}
    samples=[];order_sections={};geometry_metrics=[];total_steps=0;far_sections={}
    for split in splits:
        for row in rows(split):
            name=row["name"];raw=json.loads((HERE/split/(name+".json")).read_bytes())
            d=json.loads((HERE/(split+"-diagnostics")/(name+".json")).read_bytes())
            arms={**raw["arms"],**d["supplemental_public"],**d["privileged"]};condition=d["order"]
            counts["original-"+condition]+=1;counts["compatible-"+str(len(d["compatible"]))]+=1
            counts["distance-only-"+str(len(d["distances_only"]))]+=1
            cf=d["initial"]["shortest_complete_F"];cr=d["initial"]["shortest_complete_R"]
            physical_cost[condition+"-first-"+("F only" if cr is None else "R only" if cf is None else "F shorter" if cf<cr else "R shorter" if cr<cf else "tie")]+=1
            for k,(a,b) in d["metrics"].items():
                z=metrics.setdefault(k,[0,0]);z[0]+=a;z[1]+=b
            geometry_metrics.append(dict(name=name,geometry=row["geometry"],order=condition,metrics=d["metrics"]))
            singles={}
            for k,t in arms.items():
                v=outcomes.setdefault(k,{"outcomes":Counter(),"tier":Counter(),"first":Counter(),"changes":0,"verified_post_scores":0})
                v["outcomes"][t["outcome"]]+=1
                v["tier"][row["tier"]]+=int(t["outcome"]=="SUCCESS")
                typ=first(t);v["first"][typ]+=1;v["changes"]+=t["changed"];v["verified_post_scores"]+=t["post_score_equality"]
                total_steps+=t["steps"];singles[k]=[t["outcome"],typ]
                sub=order_sections.setdefault(condition+"-first",{}).setdefault(k,Counter())
                sub["total"]+=1;sub["wins"]+=int(t["outcome"]=="SUCCESS")
                sub["actual_first_"+typ]+=1;sub["wins_via_"+typ]+=int(t["outcome"]=="SUCCESS")
                if typ in ("F","R"):
                    w=t["first"][typ]["position"];specific=d["gold_first"] if typ==condition else d["gold_second"]
                    if w==specific:sub["contact_named_"+typ]+=1
                for kk in ("F","R"):
                    if d["initial"]["exact_"+kk]<=d["initial"]["nearest_"+kk]:continue
                    group=far_sections.setdefault(kk+"-farther",{}).setdefault(k,Counter());group["maps"]+=1
                    group["wins"]+=int(t["outcome"]=="SUCCESS")
                    if typ==kk:
                        group["this_type_first"]+=1
                        named=d["gold_first"] if typ==condition else d["gold_second"]
                        if named==t["first"][typ]["position"]:
                            group["contact_named"]+=1;group["wins_via_named"]+=int(t["outcome"]=="SUCCESS")
                        else:group["contact_decoy"]+=1
            for base in ("wave9","nearest","matched-nearest","free-type","original-type","oracle-nearest-type","nearest-F","matched-nearest-F","oracle-nearest-F"):
                for k in arms:
                    if k==base:continue
                    item=pairstats.setdefault(base+" -> "+k,{"gain":[],"loss":[],"both_success":0,"both_failure":0})
                    verdict=paired(arms[base],arms[k])
                    if verdict in ("gain","loss"):item[verdict].append(name)
                    else:item[verdict]+=1
            samples.append(dict(name=name,geometry=row["geometry"],order=condition,arms=singles))
    for item in pairstats.values():
        g=len(item["gain"]);l=len(item["loss"]);n=g+l
        item["net_successes"]=g-l
        item["two_sided_exact_mcnemar"]=min(1.,2.*sum(math.comb(n,k) for k in range(min(g,l)+1))/(2**n))
    macro={}
    for k in metrics:
        vals=[s["metrics"][k][0]/s["metrics"][k][1] for s in geometry_metrics if k in s["metrics"] and s["metrics"][k][1]]
        if vals:macro[k]=dict(maps=len(vals),mean_accuracy=sum(vals)/len(vals))
    return dict(n=len(samples),verified_complete_physical_actions=total_steps,counts=counts,learned_metrics=metrics,arms=outcomes,paired=pairstats,
                original_type=order_sections,physical_shortest_order=physical_cost,primary=samples,per_geometry_metrics=geometry_metrics,
                equal_geometry_accuracy=macro,witness_initially_farther=far_sections)

if __name__=="__main__":
    torch.set_num_threads(1)
    for phase in sys.argv[1:]:
        if phase=="register-f":register_f()
        elif phase=="summarize":
            for label,ss in (("hold-1",["hold-1"]),("hold-2",["hold-2"]),("combined",["hold-1","hold-2"])):
                put(HERE/(label+"-summary.json"),summarize(ss))
        else:run(phase)
