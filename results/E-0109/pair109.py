from verified109 import *
from collections import Counter,defaultdict
import argparse,random,concurrent.futures,types
def env():
    torch=setup()
    import numpy as np
    from protocol import course
    from policy_impl import batch,encode,Navigator,SIDE
    from maze.interface import Move
    ns=dict(torch=torch,np=np,random=random,course=course,batch=batch,encode=encode,Navigator=Navigator,SIDE=SIDE,
            Move=Move,defaultdict=defaultdict,Counter=Counter)
    for k,symbols in (("teacher_fork_probe",["drive","choose_many"]),("orientation_exploration",["collect"]),
            ("rotation_probe",["action_map","transformed"]),("retry_candidates",["rides"]),("paired_policy_suffix",["branches"]),
            ("paired_policy_data",["encode_map"]),("second_policy_decisions",["orientations"])):
        extract(source(k+".py"),symbols,ns)
    return types.SimpleNamespace(**ns)
def model(e,p):
    net=e.Navigator().eval()
    net.load_state_dict(frozen(p)["state"])
    return net

def files(arm,stage):
    if stage=="first":return [teacher(k,arm) for k in ("R28","R34")]
    if arm=="hist":return [path(k) for k in ("H33","S37")]
    return [K/"frozen"/(k+"-"+arm)/str(b)/"weights.pt" for k,b in (("H33",4096),("S37",128))]
def base(arm,stage):return K/stage/arm

def start(pool,arm,stage):
    global e,nets,rows,folder,root,mode,which,old,proof
    root=base(arm,stage)
    mode=stage
    which=arm
    folder=Y if stage=="first" else U
    e=env()
    nets={k:model(e,p) for k,p in zip(("old","new"),files(arm,stage))}
    rows=train_rows()
    if arm=="hist":
        old={r["task"]:r for r in read(folder/"data.json")["shards"]}
        proof=read(F/"paired-orientation-audit/result.json")["cases"]

def save_np(p,data):
    b=io.BytesIO()
    e.np.savez_compressed(b,**data)
    return obj(p,b.getvalue())

def process(block):
    batchrows=list(rows.values())[block:block+20]
    bases={}
    if mode=="second":
        for key in ("old","new"):bases[key]=e.rides(nets[key],batchrows,0.,SEED)
    for ix,row in enumerate(batchrows):
        tid=row["task_id"]
        out=root/"tasks"/(tid+".json")
        if out.exists():
            m=read(out)
            check(digest(out.with_suffix(".npz"))==m["sha"],"Partial")
            continue
        data={}
        for key,net in nets.items():
            if mode=="first":
                _,record=e.drive(net,e.course.CourseRide(row),{})
                sampled=e.collect(net,row,[f"E103-family28-cal/{tid}/{i}" for i in range(8)])
                data[key]=dict(task=tid,greedy=record,sampled=sampled)
            else:data[key]=dict(task=tid,greedy=bases[key][ix])
        a,b=data["old"]["greedy"],data["new"]["greedy"]
        case=dict(task=tid,old=e.branches(nets["new"],row,a),new=e.branches(nets["old"],row,b))
        arrays,tags,rejected=e.encode_map(tid,row,a,b,case,nets)
        aug=[]
        orient=[]
        for tag in tags:
            if tag["kind"]!="decision":continue
            k=tag["source"]
            trip=data[k]["greedy"] if k==tag["winner"] else next(f["record"] for f in case[k] if f["step"]==tag["step"])
            variants=e.orientations(row,tag,trip,nets["new"])
            orient.append(dict(winner=tag["winner"],step=tag["step"],source=k,commands=trip["commands"],labels=[o[3] for o in variants]))
            aug.extend(variants)
        fields=("packed_grid","geometry","local","action","prior","weight")
        if aug:arrays.update({"aug_"+k:e.np.asarray(v,dtype=t) for k,v,t in zip(fields,zip(*aug),("u1","i2","f4","i4","f4","f4"))})
        checks={}
        if which=="hist":
            if mode=="first":
                checks["base"]=[data["old"]==read(C/"calibration"/out.name),data["new"]==read(B/"cases"/out.name)]
                if orient:
                    p=filesame(F/"paired-orientation-audit/cases"/out.name,proof[tid])
                    checks["orient"]=[{k:v[k] for k in orient[0]} for v in read(p)["results"]]==orient
            else:
                checks["base"]=[a==read(F/"service-specialists/candidate1/train"/f"{block:04d}.json")[ix],
                                b==read(F/"orientation37-sources/train"/f"{block:04d}.json")[ix]]
            checks["case"]=read((P if mode=="first" else U)/"cases"/out.name)==case
            meta=read(filesame(folder/"shards"/out.name,old[tid]["receipt"]))
            checks["tags"]=tags==meta["tags"]
            with e.np.load(filesame(folder/"shards"/out.with_suffix(".npz").name,old[tid]["sha"]),allow_pickle=False) as z:
                checks["arrays"]=[k for k in z.files if not e.np.array_equal(z[k],arrays[k])]
        h=save_np(out.with_suffix(".npz"),arrays)
        bind(out,dict(tid=tid,base=data,case=case,tags=tags,orient=orient,rejected=rejected,sha=h,check=checks))
    return block

def summarize(arm,stage):
    root=base(arm,stage)
    records={}
    counts=Counter()
    fail=defaultdict(list)
    labels={k:{} for k in ("old","new")}
    stats={k:Counter() for k in labels}
    for tid,row in train_rows().items():
        p=root/"tasks"/(tid+".json")
        x=read(p)
        records[tid]=digest(p)
        check(x["tid"]==tid and x["sha"]==digest(p.with_suffix(".npz")),"Identity")
        for k,r in x["base"].items():
            win=r["greedy"]["success"]
            trials=r.get("sampled",[])
            successes=sum(z["success"] for z in trials)
            kind="greedy-finish" if win else "recoverable" if successes else "no-finish"
            stats[k].update(greedy=win,wins=successes,commands=r["greedy"]["steps"]+sum(z["steps"] for z in trials),
                       recoverable=int(kind=="recoverable"),points=len(x["case"][k]),fork_commands=sum(f["record"]["steps"] for f in x["case"][k]))
            labels[k][tid]=dict(family=row["family"],kind=kind,sampled_wins=successes,greedy=bool(win))
        for t in x["tags"]:counts[t["winner"] if t["kind"]=="decision" else "anchor"]+=1
        counts["rejected"]+=x["rejected"]
        for k,v in x["check"].items():
            ok=not v if k=="arrays" else all(v) if k=="base" else v
            if not ok:fail[k].append(tid)
    check(len(records)==960,"Train")
    print(stage,arm,counts,stats,[(k,len(v)) for k,v in fail.items()],flush=True)
    bind(root/"result.json",dict(files=records,stats=stats,labels=labels,counts=counts,fail=fail,plan=digest(root/"registration.json")))

def main(arm,stage,workers):
    check(arm in ARMS and stage in ("first","second"),"Args")
    if arm!="hist":check(not read(base("hist",stage)/"result.json")["fail"],"Archive not reproduced")
    root=base(arm,stage)
    bind(root/"registration.json",dict(archive=read(SEAL),script=digest(Path(__file__)),stage=stage,
            teachers={name(p):digest(p) for p in files(arm,stage)},arm=arm,data=digest(V),seed=SEED,
            sample="CPU torch one thread. 1 + 8 per teacher, random.Random E103-family28-cal/{tid}/{i}. Second stage greedy in 20s.",
            anchors="random.Random E103-policy-anchor/{tid}. First, median, last distinct differing states, both directions."))
    with concurrent.futures.ProcessPoolExecutor(workers,initializer=start,initargs=(workers,arm,stage)) as pool:
        jobs=[pool.submit(process,i) for i in range(0,960,20)]
        for n,j in enumerate(concurrent.futures.as_completed(jobs),1):
            j.result()
            if n%6==0:print(stage,arm,20*n,flush=True)
    summarize(arm,stage)
if __name__=="__main__":
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
