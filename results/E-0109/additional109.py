"""Only recompute training parents, targets and index streams of the confirmed X/service inputs. No optimization."""
from inventory109 import *
from inputs109 import target_bank
from hashlib import blake2b
X=F/"achieved-goal-diversity"
SV=F/"service-positive-preparation"
PARENT=F/"achieved-elite"
def build(arm):
    setup()
    from protocol import course,identity
    from maze.grid import destination,wave
    from maze.interface import Move
    sys.path.insert(0,str(oldfile(R/"E-0018/audit/audit_splits.py").parent))
    from audit_splits import shape
    ns=dict(course=course,identity=identity,wave=wave,Move=Move,destination=destination,shape=shape,defaultdict=defaultdict,random=random)
    extract(source("frontier_data.py"),["register_row"],ns)
    extract(source("endpoint_data.py"),["relocate"],ns)
    extract(support(F/"achieved_goal_diversity.py").read_text("utf8"),["first_move","match"],ns)
    extract(support(F/"service_achieved_goals.py").read_text("utf8"),["geodesic_arrivals","observe","finish","choose"],ns)
    root=K/"additional"/arm
    src=K/"first"/arm
    pilots=read(src/"result.json")
    nat=NATIVE/arm
    native=read(filesame(nat/"first680.json",read(nat/"result.json")["early"]))["best"]
    goals,prov=target_bank(arm)
    grouped=defaultdict(list)
    for pool in goals.values():
        for row in pool:grouped[prov[row["task_id"]]["task"]].append(row)
    train=train_rows()
    check(all(r["geometry"]==train[t]["geometry"]==shape(r["grid"]) and r["feasible_length"]==prov[r["task_id"]]["geometric"]
         for t,v in grouped.items() for r in v),"Goal geodesic")
    hist=arm=="hist"
    if not hist:check((K/"additional/hist/data.json").is_file(),"Historical first")
    key=bind(root/"plan.json",dict(script=digest(Path(__file__)),arm=arm,first=digest(src/"result.json"),bank=digest(nat/"first680.json"),
            goals=sha(pack(goals)),source=sha(pack(prov)),support=digest(SUP/"seal.json"),archive=digest(SEAL),rng="E103-equal-radius-achieved/task; E103-physical-reached-service/geometry"))
    option={}
    owner={}
    pairs={}
    lengths={"x":{},"service":{}}
    receipts={}
    services={"hard":[],"safe":[]}
    count=Counter()
    for i,(t,row) in enumerate(sorted(train.items())):
        dest0=root/"parents"/(t+".json")
        if not dest0.exists():
            base=read(filesame(src/"tasks"/dest0.name,pilots["files"][t]))["base"]["new"]
            seq=[base["greedy"],*base["sampled"]]
            alt=ns["match"](row,grouped[t],prov,seq) if t in grouped else {}
            if t in native:seq.append(native[t]["record"])
            service=ns["choose"](row,seq)
            bind(dest0,dict(registration=key,parent=t,matches=alt,service=service))
        d=read(dest0)
        check(d["registration"]==key,"Old")
        receipts[t]=digest(dest0)
        if hist:
            if t in grouped:check(read(support(X/"cases"/dest0.name))["matches"]==d["matches"],"Alternatives "+t)
            orig=read(support(F/"service-achieved-goals/train"/dest0.name))
            check(all(orig[k]==v for k,v in d["service"].items()),"Service "+t)
        for sid,match in d["matches"].items():
            owner[sid]=t
            option[sid]=[]
            for x in match["extra"]:
                v=x["task"]["task_id"]
                check(v not in lengths["x"] and x["record"]["success"],"Extra")
                lengths["x"][v]=x["record"]["steps"]
                option[sid].append(v)
                count["x_new_heading"]+=int(x["first"]!=match["original_heading"])
        for p in d["service"]["pairs"]:
            m={}
            for s in ("hard","safe"):
                services[s].append(p[s]["task"])
                v=p[s]["task"]["task_id"]
                check(v not in lengths["service"] and p[s]["record"]["success"],"Pair")
                m[s]=v
                lengths["service"][v]=p[s]["record"]["steps"]
            pairs.setdefault(t,[]).append(m)
            count.update(pairs=1,exact=p["length_gap"]==0)
            if p["hard"]["source_index"]==9 or p["safe"]["source_index"]==9:count["uses680"]+=1
        if (i+1)%240==0:print(arm,"inputs",i+1,flush=True)
    count.update(services=len(pairs),strata=len(option),extra=len(lengths["x"]),matched=sum(bool(z) for z in option.values()),
             x_parents=len({owner[t] for t,v in option.items() if v}))
    data=dict(registration=key,receipts=receipts,x=dict(options=option,parents=owner),service=dict(parents=pairs),lengths=lengths,stats=count)
    if hist:
        check(services==read(support(F/"service-goal-holdout/train.json")),"Service order")
        for branch,folder in (("x",X),("service",SV)):
            saved=read(support(folder/"data.json"))
            check(all(saved[k]==v for k,v in data[branch].items()),"Order")
            check(sorted(lengths[branch])==saved["ids"] and [lengths[branch][s] for s in saved["ids"]]==[i for z in saved["shards"] for i in z["lengths"]],"Lengths")
            for j,z in enumerate(saved["shards"]):
                filesame(support(folder/"shards"/f"{j:03}.npz"),z["sha"])
    print(arm,dict(count),flush=True)
    bind(root/"data.json",data)

def base_layout(arm,kind):
    src=H/"banks"/(kind+"-"+native_arm(arm))
    m=read(oldfile(src/"manifest.json"))
    ids=read(oldfile(src/"ids.json"))
    channels=[]
    for j,z in enumerate(m["shards"]):
        with np.load(filesame(oldfile(src/f"{j:02}.npz"),z["file"]),allow_pickle=False) as x:
            channels.append(8*x["parent" if kind=="native" else "task"].astype(np.int32)+x["orientation"])
    keys=np.concatenate(channels)
    edges=np.flatnonzero(np.r_[True,keys[1:]!=keys[:-1],True])
    check(np.array_equal(keys[edges[:-1]],np.arange(8*len(ids))),"base")
    by=defaultdict(lambda:defaultdict(list))
    for j,(_,parent,family) in enumerate(ids):by[family][parent].append(j)
    nested=[[p[z] for z in sorted(p)] for _,p in sorted(by.items())] if kind=="goal" else [sorted(j for group in p.values() for j in group) for _,p in sorted(by.items())]
    return ids,nested,edges
def sample(arm):
    setup()
    root=K/"additional"/arm
    data=read(root/"data.json")
    ns=dict(np=np,blake2b=blake2b,BATCH=96,ARMS=("one-extra","all-extra"))
    extract(source("elite_initializer.py"),["draw"],ns)
    ns["base_draw"]=ns["draw"]
    extract(support(F/"achieved_elite.py").read_text("utf8"),["draw_mixed"],ns)
    extract(support(F/"achieved_diversity_training.py").read_text("utf8"),["replace_indices"],ns)
    extract(support(F/"service_positive_preparation.py").read_text("utf8"),["new_indices"],ns)
    if arm=="hist":p=support(N/"models/warm/state.pt")
    else:
        p=next(support(D/f) for f in sup()["files"] if "/W-"+arm+"/generations/" in f and f.endswith("state.pt"))
        rec=read(filesame(support(p.parent/"receipt.json"),support(p.parent/"COMMIT").read_text()))
        filesame(p,rec["state"])
    st=frozen(p)
    check(st["step"]==8192 and all(int(s["step"])==8192 for s in st["adam"]["state"].values()),"W28")
    ni,f,b=base_layout(arm,"native")
    gi,nested,offsets=base_layout(arm,"goal")
    if arm!="new":check([x[0] for x in gi]==read(support(PARENT/"data-registration.json"))["tasks"],"Layout")
    n=b[-1]
    total=n+offsets[-1]
    cols={}
    ids={}
    index={}
    for k in ("x","service"):
        lengths=data["lengths"][k]
        ids[k]=sorted(lengths)
        index[k]={t:i for i,t in enumerate(ids[k])}
        cols[k]=np.r_[0,np.cumsum(np.repeat([lengths[t] for t in ids[k]],8))]
    options=[[index["x"][k] for k in data["x"]["options"][tid]] for tid,_,_ in gi]
    by=defaultdict(list)
    tr=train_rows()
    for t,pairs in sorted(data["service"]["parents"].items()):
        by[tr[t]["family"]].append([{s:index["service"][p[s]] for s in ("hard","safe")} for p in pairs])
    bands=([by[k] for k in sorted(by)],cols["service"])
    rng=np.random.default_rng(SEED)
    rng.bit_generator.state=st["rng"]
    runs={"one-extra":16384,"all-extra":16384,"hard":16384,"safe":12288}
    buffers={a:bytearray() for a in runs}
    states={}
    for step in range(8193,16385):
        base=ns["draw_mixed"](rng,f,b,n,nested,offsets)
        for a,end in runs.items():
            if step>end:continue
            if a in ns["ARMS"]:z=ns["replace_indices"](base,(f,b,n,nested,offsets,options,cols["x"]),a)
            else:
                z=base.copy()
                z[-12:]=total+ns["new_indices"](base,bands,a)
            buffers[a].extend(z.astype("<i8").tobytes())
        if step in runs.values():states[step]=rng.bit_generator.state
    doc={}
    for a,v in buffers.items():
        branch="x" if a in ns["ARMS"] else "service"
        end=runs[a]
        z=np.frombuffer(v,dtype="<i8").reshape((-1,96))
        extra=z[z>=total]-total
        seen=np.searchsorted(cols[branch][1:],extra,side="right")//8
        hits=Counter(ids[branch][i] for i in seen)
        check((branch=="x" or len(extra)==len(z)*12) and len(z)==end-8192,"Exposure")
        code=obj(root/(a+".bin"),bytes(v))
        doc[a]=dict(indices=code,shape=list(z.shape),budget=end,replaced=len(extra),hits=dict(hits),rng=states[end],unique=len(hits))
        if arm=="hist":
            state=frozen(support((X if branch=="x" else SV)/a/"models/warm/state.pt"))
            if state["step"]==end:check(states[end]==state["rng"],"Sampler")
            elif state["step"]>end:
                rr=np.random.default_rng()
                rr.bit_generator.state=states[end]
                for i in range(end,state["step"]):ns["draw"](rr,f,b)
                check(rr.bit_generator.state==state["rng"],"Tail RNG")
            else:raise ValueError("Sampler bound")
            doc[a]["archive_rng_checked"]=state["step"]
        print(arm,a,code[:12],len(extra),len(hits),flush=True)
    bind(root/"sampling.json",dict(script=digest(Path(__file__)),inputs=digest(root/"data.json"),w28=dict(path=name(p),file=digest(p),net=fingerprint(st["net"]),rng=st["rng"],adam=fingerprint(st["adam"])),runs=doc))
if __name__=="__main__":
    for arm in sys.argv[1:]:
        check(arm in ARMS,"arm")
        build(arm)
        sample(arm)
