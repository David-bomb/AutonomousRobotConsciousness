from inventory109 import *
from pair109 import env,model,files
from copy import deepcopy
import concurrent.futures
def qroot(arm):return K/"side"/arm
def init(arm,allow):
    global e,actor,rows,pool,root,which,cert,meta,labels,levels,at_choice,shape
    which=arm
    root=qroot(arm)
    rows=train_rows()
    cert=allow
    e=env()
    from protocol import identity
    from maze.grid import wave
    sys.path.insert(0,str(R/"E-0018/audit"))
    from audit_splits import shape
    actor=model(e,files(arm,"second")[1])
    ns=dict(course=e.course,identity=identity,wave=wave,shape=shape,LEVELS=("tight","one","three","native"))
    extract(source("frontier_data.py"),["register_row"],ns)
    extract(source("observed_side_passages.py"),["levels"],ns)
    extract(source("side_passage_transfer_probe.py"),["at_choice"],ns)
    levels,at_choice=ns["levels"],ns["at_choice"]
    nat=NATIVE/arm
    meta=read(nat/"result.json")
    pool=read(filesame(nat/"pool.json",meta["pool"]))["best"]
    labels=read(K/"second"/arm/"result.json")["files"]
def process(t):
    target=root/"tasks"/(t+".json")
    if target.exists():
        a=read(target)
        if a.get("file"):filesame(target.with_suffix(".npz"),a["file"])
        return t
    row=rows[t]
    w=pool[t]["record"]
    b=read(filesame(K/"second"/which/"tasks"/target.name,labels[t]))["base"]["new"]["greedy"]
    tight=levels(row,w)["tight"]
    geo=tight["row"]["geometry"]
    if geo not in cert:
        check(which!="hist","Original eligibility")
        bind(target,dict(parent=t,narrow_geometry=geo,withheld=True))
        return t
    narrow=e.rides(actor,[tight["row"]],0.,SEED)[0]
    tight["greedy"]=narrow
    i,s=at_choice(dict(row=row,greedy=b),tight)
    alt=None
    if i is not None:
        cache={}
        check(e.drive(actor,deepcopy(s),cache)[1]==b,"Base path")
        alt=s.record() if s.step(int(narrow["commands"][i]))[1] else e.drive(actor,s,cache)[1]
        check(alt["commands"][:i]==b["commands"][:i] and alt["commands"][i]!=b["commands"][i],"Switch")
    out=dict(parent=t,family=row["family"],collision=False,original=b,narrow=narrow,narrow_geometry=geo,
             feasible=[row["feasible_length"],tight["row"]["feasible_length"]],step=i,counterfactual=alt)
    if which=="hist":
        old=read(oldfile(J/"cases"/target.name))
        check(all(old[k]==v for k,v in out.items()),(t,[k for k,v in out.items() if old[k]!=v]))
    if alt and alt["success"]!=b["success"]:
        helpful=bool(alt["success"])
        w,l=(alt,b) if helpful else (b,alt)
        a,c=int(w["commands"][i]),int(l["commands"][i])
        tag=dict(step=i,cmd=a,reward=w["actual_return"])
        aug=e.orientations(row,tag,w,actor)
        blocks=[]
        for j,r in enumerate(aug):
            mirror,turns=divmod(j,4)
            moves=e.action_map(turns,bool(mirror))
            s=e.course.CourseRide(e.transformed(row,turns,bool(mirror)))
            for h,cmd in enumerate(l["commands"],1):check(s.step(moves[int(cmd)])[1]==(h==l["steps"]),"Other terminal")
            z=s.record()
            check(all(z[k]==l[k] for k in ("success","status","shortest","steps","refuels","repairs","bumps")),"Transform")
            check(r[3]==moves[a] and moves[c]!=moves[a],"Label")
            blocks.append((*r,moves[c]))
        out.update(helpful=helpful,winner=a,loser=c)
        buf=io.BytesIO()
        np.savez_compressed(buf,**{k:np.asarray(v,dtype=d) for k,v,d in zip(("packed_grid","geometry","local","winner","prior","weight","loser"),
                 zip(*blocks,strict=True),("u1","i2","f4","i4","f4","f4","i4"),strict=True)})
        out["file"]=obj(target.with_suffix(".npz"),buf.getvalue())
    bind(target,out)
    return t
def main(arm,workers):
    check(arm in ARMS,"Arm")
    root=qroot(arm)
    nat=NATIVE/arm
    old=read(oldfile(J/"result.json"))
    cert={read(filesame(oldfile(J/"cases"/(t+".json")),v))["narrow_geometry"] for t,v in old["cases"].items()}
    shape_src=oldfile(R/"E-0018/audit/audit_splits.py")
    sys.path.insert(0,str(shape_src.parent))
    from audit_splits import shape
    check(not (cert & {shape(r["grid"]) for r in lines(oldfile(DEV))}),"Dev collision")
    if arm!="hist":check(read(qroot("hist")/"result.json")["exact"],"Original first")
    meta=read(nat/"result.json")
    rows=read(filesame(nat/"pool.json",meta["pool"]))["best"]
    second=K/"second"/arm/"result.json"
    check(not read(second)["fail"],"second bank")
    reg=bind(root/"registration.json",dict(script=digest(Path(__file__)),arm=arm,pool=meta["pool"],second=digest(second),
        teacher=digest(files(arm,"second")[1]),seed=SEED,eligibility="Only previously accepted narrow geometries, no access to any private split. Missing certificates are withheld before policy evaluation.",
        certificates=sha(pack(sorted(cert))),archive=digest(SEAL),dev=digest(DEV)))
    hs={}
    with concurrent.futures.ProcessPoolExecutor(workers,initializer=init,initargs=(arm,cert)) as wp:
        for i,t in enumerate(wp.map(process,sorted(rows)),1):
            hs[t]=digest(root/"tasks"/(t+".json"))
            if i%150==0:print(arm,i,flush=True)
    stats=Counter()
    withheld=[]
    parents=[]
    arrays=defaultdict(list)
    for t,h in sorted(hs.items()):
        p=root/"tasks"/(t+".json")
        d=read(filesame(p,h))
        if d.get("withheld"):
            withheld.append(t)
            continue
        stats.update(maps=1,choices=d["counterfactual"] is not None,original=d["original"]["success"])
        if not d.get("file"):continue
        parents.append(dict(task=t,family=d["family"],helpful=d["helpful"],step=d["step"]))
        stats.update(helpful=d["helpful"],protective=not d["helpful"])
        with np.load(filesame(p.with_suffix(".npz"),d["file"]),allow_pickle=False) as rec:
            for k,v in rec.items():arrays[k].append(v)
    merged={k:np.concatenate(v) for k,v in arrays.items()}
    if arm=="hist":
        check(parents==read(oldfile(S/"data.json"))["parents"] and len(hs)==771 and not withheld,"parents")
        with np.load(oldfile(S/"native-states.npz"),allow_pickle=False) as z:
            check(set(z.files)==set(merged) and all(z[k].dtype==merged[k].dtype and np.array_equal(z[k],merged[k]) for k in z.files),"Archive arrays")
    buf=io.BytesIO()
    np.savez_compressed(buf,**merged)
    file=obj(root/"native-states.npz",buf.getvalue())
    links={p["task"]:meta["links"][p["task"]] for p in parents if p["task"] in meta["links"]}
    pilot={t for t in old["cases"] if read(oldfile(J/"cases"/(t+".json")))["group"]=="pilot"}
    helpful=[p for p in parents if p["helpful"]]
    ext=sum(p["task"] not in pilot for p in helpful)
    fam=len({p["family"] for p in helpful})
    gate=len(helpful)>=45 and fam>=6 and ext>=15 and stats["protective"]>=8
    print(arm,stats,"withheld",len(withheld),"linked",len(links),"gate",gate,flush=True)
    bind(root/"result.json",dict(registration=reg,stats=stats,cases=hs,parents=parents,withheld=withheld,links=links,file=file,
        eligible_fixed_pilot=gate,extension=ext,families=fam,exact=arm=="hist",columns=tensors(merged)))
if __name__=="__main__":main(sys.argv[1],int(sys.argv[2]))
