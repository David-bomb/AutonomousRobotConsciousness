"""Count transfers to the 24 side slots and reconstruct indices, with source identity and public-state changes separate."""
from compare109 import *
from s38_gate109 import prove
from additional109 import X,SV,support
def material(arm):
    root=K/"additional"/arm
    v=read(root/"data.json")
    t=read(root/"sampling.json")
    check(t["inputs"]==digest(root/"data.json"),"Sampling")
    counts=Counter()
    parents=set()
    by_id={}
    for task,h in v["receipts"].items():
        z=read(filesame(root/"parents"/(task+".json"),h))
        for pair in z["service"]["pairs"]:
            for kind in ("hard","safe"):
                p=pair[kind]
                by_id[p["task"]["task_id"]]=[task,p["record"]["commands"]]
                if p["source_index"]==9:
                    parents.add(task)
                    counts[kind]+=1
        for e in z["matches"].values():
            for candidate in e["extra"]:
                by_id[candidate["task"]["task_id"]]=[task,candidate["record"]["commands"]]
    hits={}
    for key,run in t["runs"].items():
        filesame(root/(key+".bin"),run["indices"])
        rows=Counter()
        for tid,n in run["hits"].items():rows[by_id[tid][0]]+=n
        hits[key]=dict(parents=rows,distinct=len(rows),covered=run["unique"],replaced=run["replaced"],indices=run["indices"],budget=run["budget"])
    check(all(k in by_id for z in v["lengths"].values() for k in z),"Coverage")
    m=read(NATIVE/arm/"first680.json")["best"]
    dep={t:m[t] for t in parents}
    chosen={q["branch"]:k for k,q in selected.items()}
    active={t:chosen[z["locator"][0]] for t,z in dep.items() if z["source"]=="online" and z["locator"][0] in chosen}
    if arm=="hist":
        check(t["w28"]["file"]==read(support(X/"training-registration.json"))["original_adam"]==read(support(SV/"training-registration.json"))["source_state"],"Historical W28")
    return dict(counts=v["stats"],receipts=digest(root/"data.json"),sampling=digest(root/"sampling.json"),w28=t["w28"]["file"],streams=hits,
        nominated_service_parents=sorted(parents),selected16=active,source_uses=counts),v,t,by_id

def x_compare():
    m={k:material(k) for k in ARMS}
    diffs={}
    for x,y in (("hist","old"),("hist","new"),("old","new")):
        a,p,r,g=m[x]
        b,q,s,h=m[y]
        changes={}
        for arm in a["streams"]:
            l=r["runs"][arm]
            u=s["runs"][arm]
            check(l["budget"]==u["budget"],"budget")
            i=set(l["hits"])
            j=set(u["hits"])
            v=set(a["streams"][arm]["parents"])
            w=set(b["streams"][arm]["parents"])
            changes[arm]=dict(shared=len(i&j),lost=len(i-j),gained=len(j-i),parent_shared=len(v&w),parent_lost=len(v-w),
                parent_gained=len(w-v),different_witness=sum(g[k]!=h[k] for k in i&j),same_indices=l["indices"]==u["indices"])
        old=set(p["x"]["options"])
        now=set(q["x"]["options"])
        diffs[x+"_"+y]=dict(streams=changes,shared_strata=len(old&now),changed_extras=sum(p["x"]["options"][k]!=q["x"]["options"][k] for k in old&now),
                 changed_service_parents=sum(p["service"]["parents"].get(t)!=q["service"]["parents"].get(t) for t in set(p["service"]["parents"])|set(q["service"]["parents"])))
    direct=read(I/"next.json")["inputs"]
    for k in ("goal-count-all-extra","service-pos-hard","service-pos-safe"):
        source=direct[k]
        check(source["prep"]==m["hist"][0]["streams"][k.split("pos-")[-1] if k.startswith("service") else "all-extra"]["budget"],"Budget")
        if k.startswith("goal-count"):check(digest(path("X23"))==source["source"],"X23")
    print("Additional",[(k,v[0]["counts"]) for k,v in m.items()],flush=True)
    bind(OUT/"additional.json",dict(arms={k:v[0] for k,v in m.items()},delta=diffs,code=digest(Path(__file__)),
        scope="Inputs and reconstructed draws for X and service. No new auxiliary training; old auxiliary tapes fixed."))
def s38():
    old24=read(I/"next.json")["inputs"][S.name]["exposure"]
    total={}
    previous={}
    for arm in ARMS:
        prove(arm)
        inp=read(K/"preflight"/(arm+".json"))
        home=BR/("S38-"+arm)
        actual=read(home/"closed.json")
        runs=actual["exposure"]
        if arm=="hist":
            check(all(runs.get(k)==v for k,v in old24.items()) and sum(old24.values())==16717,"Historical draws")
        check(sum(runs.values())==24*2048 and len(runs)==inp["new_maps"],"Slots")
        exposure=Counter()
        real=Counter()
        for t,k in inp["linked"].items():
            exposure[k]+=runs[t]
            real[k]+=1
        original_draws=sum(runs.get(t,0) for t in old24)
        if arm=="hist":
            check(all(real[k]==q["side"] and exposure[k]==q["side_draws"] for k,q in selected.items()),"Branch exposure")
        slots=read(K/"side"/arm/"result.json")["parents"]
        with np.load(K/"side"/arm/"native-states.npz",allow_pickle=False) as z:
            prev={p["task"]:dict(state=sha(b"".join(z[k][8*i:8*i+8].tobytes() for k in ("packed_grid","geometry","local"))),
                targets=sha(z["prior"][8*i:8*i+8].tobytes()),winner=sha(z["winner"][8*i:8*i+8].tobytes()),weight=sha(z["weight"][8*i:8*i+8].tobytes())) for i,p in enumerate(slots)}
        previous[arm]=prev
        q=read(NATIVE/arm/"result.json")
        total[arm]=dict(stats=inp["stats"],cases=inp["new_maps"],slots=sum(runs.values()),certified=inp["verified_geometry"],available=inp["available"],
           withheld=len(inp["unknown_geometry"]),old_unverified=len(inp["lost_unverified"]),old82_common=len(inp["shared"]),old82_gained=len(inp["gained"]),
           old82_lost=len(inp["lost"]),old24_common=len(inp["old24"]),old24_draws=original_draws,selected_here=len(inp["linked"]),
           selected_draws=sum(exposure.values()),linked_counts=dict(real),linked_draws=dict(exposure),
           active_sources=len(exposure),pool=digest(NATIVE/arm/"result.json"),end=digest(home/"closed.json"),
           first=len(read(NATIVE/arm/"first680.json")["best"]),later=len(read(NATIVE/arm/"next703.json")["best"]),
           early_changes=read(NATIVE/arm/"first680.json")["difference"],late_changes=read(NATIVE/arm/"next703.json")["difference"])
    changes={}
    for x,y in (("hist","old"),("hist","new"),("old","new")):
        a,b=previous[x],previous[y]
        both=set(a)&set(b)
        changes[x+"_"+y]=dict(gained=sorted(set(b)-set(a)),lost=sorted(set(a)-set(b)),shared=len(both),
           equal={k:sum(a[t][k]==b[t][k] for t in both)for k in ("state","targets","winner","weight")},
           identical=sum(a[t]==b[t] for t in both))
    bind(OUT/"side.json",dict(arms=total,labels=previous,delta=changes,code=digest(Path(__file__))))
    print("Side",[(k,z["cases"],z["selected_draws"]) for k,z in total.items()],flush=True)
if __name__=="__main__":
    if "x" in sys.argv:x_compare()
    if "side" in sys.argv:s38()
