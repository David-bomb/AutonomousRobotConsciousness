"""Recreate H29, S37 or S38 from frozen train-only data. Full states and exact index stream."""
from verified109 import *
from collections import defaultdict,Counter
from types import SimpleNamespace
import random,time
import numpy as np
from unittest.mock import patch

def oldfile(p):
    return filesame(p,mount()["files"][name(p)]["sha"])
def unpack(p):
    grid=np.empty((len(p),64,64),dtype=np.uint8)
    grid[:,:,0::2]=p&15
    grid[:,:,1::2]=p>>4
    return grid

def base_data(arm):
    root=H/"banks"/("native-"+native_arm(arm))
    meta=read(oldfile(root/"manifest.json"))
    layout=read(oldfile(root/"ids.json"))
    catalog=defaultdict(list)
    for i,(_,par,fam) in enumerate(layout):catalog[fam].append(i)
    families=[v for _,v in sorted(catalog.items())]
    size=meta["rows"]
    keys=np.empty(size,dtype=np.int32)
    pos=0
    data={}
    for i,z in enumerate(meta["shards"]):
        p=oldfile(root/f"{i:02}.npz")
        check(digest(p)==z["file"],"Data "+str(i))
        if arm!="new":check(digest(p)==digest(oldfile(N/"data"/p.name)),"Old arrays")
        end=pos+z["states"]
        with np.load(p,allow_pickle=False) as x:
            keys[pos:end]=x["parent"].astype(np.int32)*8+x["orientation"]
            for k in ("geometry","local","grids","action","reward"):
                block=x[k]
                if k not in data:data[k]=np.empty((size,*block.shape[1:]),dtype=block.dtype)
                data[k][pos:end]=block
        pos=end
    edges=np.flatnonzero(np.r_[True,keys[1:]!=keys[:-1],True])
    check(pos==size and np.array_equal(keys[edges[:-1]],np.arange(8*len(layout))),"Bounds")
    return data,families,edges,digest(root/"manifest.json")

def bank(tag,arm):
    import torch
    root=K/("second" if tag=="S38" else "first")/arm
    result=read(root/"result.json")
    check(not result["fail"] and digest(root/"registration.json")==result["plan"],"Pair gate")
    rows=train_rows()
    native,nf,nb,banksha=base_data(arm)
    ns=dict(np=np,BATCH=96,torch=torch)
    extract(source("elite_initializer.py"),["draw"],ns)
    ns["base_draw"]=ns["draw"]
    extract(source("paired_policy_student.py"),["draw"],ns)
    paired=SimpleNamespace(draw=ns["draw"])
    ns["paired"]=paired
    extract(source("consensus_student.py"),["cross_entropy"],ns)
    width=len(native["action"])
    by=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    lookup=[]
    parts=defaultdict(list)
    aug=defaultdict(list)
    where=[]
    variant_count=0
    order=list(rows) if tag=="S38" else sorted(rows)
    if arm=="hist":
        orig=read((U if tag=="S38" else Y)/"data.json")["shards"]
        check(order==[z["task"] for z in orig],"Original order")
    for tid in order:
        p=root/"tasks"/(tid+".json")
        c=read(filesame(p,result["files"][tid]))
        with np.load(filesame(p.with_suffix(".npz"),c["sha"]),allow_pickle=False) as x:
            for k in ("packed_grid","geometry","local","hard","weight"):parts[k].append(x[k])
            if tag=="S37" and "aug_action" in x.files:
                for k in ("packed_grid","geometry","local","action","weight"):aug[k].append(x["aug_"+k])
        for t in c["tags"]:
            sort="anchor" if t["kind"]=="anchor" else t["winner"]
            by[sort][rows[tid]["family"]][tid].append(len(lookup))
            lookup.append((tid,t))
            where.append(variant_count if sort!="anchor" else -1)
            if sort!="anchor":variant_count+=8
    cols={k:np.concatenate(v) for k,v in parts.items()}
    n=len(lookup)
    cols["grids"]=unpack(cols["packed_grid"])
    values={k:[native[k],cols[k]] for k in ("grids","geometry","local")}
    values["reward"]=[native["reward"],cols["weight"]]
    values["action"]=[native["action"].astype(np.int32),8+np.arange(n,dtype=np.int32)]
    table=[np.eye(8,dtype=np.float32),cols["hard"]]
    strata={k:[[tasks[t] for t in sorted(tasks)] for _,tasks in sorted(faml.items())] for k,faml in by.items()}
    params=(nf,nb,width,strata)
    offset=n+width
    parents=[]
    if tag=="S37":
        vals={k:np.concatenate(v) for k,v in aug.items()}
        check(len(vals["action"])==variant_count,"Augmented rows")
        inds=np.array(where,dtype=np.int32)
        inds[inds!=-1]+=offset
        params=(params,inds)
        extract(source("paired_orientation_student.py"),["draw"],ns)
        values["action"].append(vals["action"])
    elif tag=="S38":
        sr=K/"side"/arm
        v=read(sr/"result.json")
        with np.load(filesame(sr/"native-states.npz",v["file"]),allow_pickle=False) as x:
            vals={k:x[k] for k in x.files}
        parents=v["parents"]
        groups={True:defaultdict(list),False:defaultdict(list)}
        for i,p in enumerate(parents):groups[p["helpful"]][p["family"]].append(i)
        buckets=[[item[k] for k in sorted(item)] for item in (groups[True],groups[False])]
        check(all(buckets) and len(vals["prior"])==8*len(parents),"Side data")
        params=(params,offset,buckets)
        extract(source("side_passage_student.py"),["draw"],ns)
        table.append(vals["prior"])
        values["action"].append(8+n+np.arange(len(vals["prior"]),dtype=np.int32))
    if tag in ("S37","S38"):
        vals["grids"]=unpack(vals["packed_grid"])
        for k in ("grids","local","geometry"):values[k].append(vals[k])
        values["reward"].append(vals["weight"])
    joined={k:np.concatenate([x.astype(v[0].dtype,copy=False) for x in v]) for k,v in values.items()}
    labels=np.concatenate(table)
    check(int(joined["action"].max())<len(labels),"Label index")
    return SimpleNamespace(data=joined,opts=params,draw=ns["draw"],loss=ns["cross_entropy"],table=labels,parents=parents,
        offset=offset,native=banksha,pair=digest(root/"result.json"),states=len(joined["action"]),width=width,n=n)

def dev(torch,course,net,label,b,folder,key,desc):
    out=K/"frozen"/label/str(b)
    bind(out/"binding.json",dict(key=key,state=name(folder),budget=b,description=desc,dev=digest(oldfile(DEV))))
    file=out/"weights.pt"
    if not file.exists():put(file,encode(dict(encoder="cnn",state=dict(net.state_dict()))))
    weights=frozen(file)["state"]
    check(all(torch.equal(t.cpu(),weights[k]) for k,t in net.state_dict().items()),"Frozen")
    rows=course.assess_rows("dev")
    ids=[v["name"] for v in rows]
    check(ids==[v["name"] for v in lines(DEV)] and len(set(ids))==100,"Dev")
    net.eval()
    with torch.inference_mode(),patch.object(course,"note",lambda *a,**kw:None):
        score=course.evaluate(net,rows,out/"dev",file)
    panel=read(out/"dev/rides.json")
    check(read(out/"dev/plan.json")==dict(weights=digest(file),greedy=True,ids=ids) and len(panel)==100 and
          set(ids)=={v["name"] for v in panel} and sum(v["success"] for v in panel)==score["successes"],"Scores")
    net.train()
    return dict(weights=digest(file),rides=digest(out/"dev/rides.json"),dev=score["successes"],actions=sum(r["steps"] for r in panel))
def tensors(data):
    h={}
    for k,v in data.items():h[k]=sha(memoryview(np.ascontiguousarray(v)))
    return h

def run(tag,arm):
    torch=setup(True)
    from protocol import course
    from policy_impl import Navigator
    label=tag+"-"+arm
    check(tag in ("H29","S37","S38") and arm in ARMS,"Identity")
    code=mount()["branches"][tag]
    root=BR/label
    src=teacher("R34",arm) if tag!="S38" else (path("S37") if arm=="hist" else K/"frozen"/("S37-"+arm)/"128/weights.pt")
    if arm=="hist":check(digest(src)==code["initial"],"Historical parent")
    else:check((BR/(tag+"-hist")/"closed.json").exists(),"Anchor first")
    points=sorted(int(b) for b in code["points"])
    check(points[-1]==2048,"Grid")
    inputs=bank(tag,arm)
    plan=dict(label=label,arm=arm,source=name(src),donor=digest(src),script=digest(Path(__file__)),archive=digest(SEAL),
        seed=SEED,profile=profile(torch),native=inputs.native,paired=inputs.pair,rows=inputs.states,columns=tensors(inputs.data),
        table=sha(memoryview(inputs.table)),selected=code["selected"],lr=.0001,T=.25,clip=1.,batch=96,budgets=points,
        side=digest(K/"side"/arm/"result.json") if tag=="S38" else None)
    reg=bind(root/"registration.json",plan)
    if (root/"closed.json").exists():
        check(read(root/"closed.json")["registration"]==reg,"Conflict")
        return
    net=Navigator().cuda()
    net.load_state_dict(torch.load(src,weights_only=True,map_location="cuda")["state"])
    optim=torch.optim.Adam(net.parameters(),lr=.0001)
    rng=np.random.default_rng(SEED)
    table=torch.from_numpy(inputs.table).cuda()
    hits=Counter()
    traces=hashlib.sha256()
    step=0
    total=0.
    key=""
    scores={}
    for bound in points:
        since=step
        buf=[]
        metrics=[]
        while step<bound:
            idx=inputs.draw(rng,inputs.opts,None)
            check(len(idx)==96 and idx.min()>=0 and idx.max()<inputs.states,"Index")
            if tag=="S38":
                for j in (idx[-24:]-inputs.offset)//8:hits[inputs.parents[j]["task"]]+=1
            buf.append(idx.astype("<i8").tobytes())
            def tensor(k,dtype):return torch.as_tensor(inputs.data[k][idx],dtype=dtype,device="cuda")
            logits=net(tensor("grids",torch.uint8),tensor("geometry",torch.long),tensor("local",torch.float32))
            loss=inputs.loss(logits,table[tensor("action",torch.long)],tensor("reward",torch.float32))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            total+=float(loss.detach())
            metrics.append((float(loss.detach()),float(norm)))
            step+=1
        require_strict(torch)
        check(all(int(v["step"])==step for v in optim.state.values()),"Adam")
        folder=root/str(bound)
        raw=b"".join(buf)
        traces.update(raw)
        state=dict(net=net.state_dict(),adam=optim.state_dict(),step=step,sum_loss=total,rng=rng.bit_generator.state,
            python=random.getstate(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),hits=dict(hits))
        info=dict(registration=reg,step=step,start=since,previous=key,draws=obj(folder/"draws.bin",raw),
            stats=obj(folder/"metrics.bin",np.asarray(metrics,dtype="<f8").tobytes()),cumulative=traces.hexdigest(),
            parts={k:fingerprint(v) for k,v in state.items()})
        if not (folder/"state.pt").exists():put(folder/"state.pt",encode(state))
        info["state"]=digest(folder/"state.pt")
        check({k:fingerprint(v) for k,v in frozen(folder/"state.pt").items()}==info["parts"],"Read back")
        key=bind(folder/"receipt.json",info)
        obj(folder/"COMMIT",key.encode())
        hist=oldfile(D/code["path"]/str(bound)/"weights.pt")
        old=frozen(hist)["state"]
        scores[bound]=dict(**dev(torch,course,net,label,bound,folder,key,dict(step=step)),
            key=key,train_loss=total/step,historical=code["points"][str(bound)]["dev"],
            same_net=all(torch.equal(t.cpu(),old[k]) for k,t in state["net"].items()),
            draws=info["cumulative"],norms_gt0=sum(n>0 for _,n in metrics))
        print(label,step,scores[bound]["dev"],scores[bound]["same_net"],flush=True)
    if arm=="hist":
        old=frozen(oldfile(D/code["path"]/"state.pt"))
        check(old["rng"]==state["rng"],"Historical sampler state")
        if tag in ("H29","S38"):
            q=read(I/"next.json")["inputs"][Y.name if tag=="H29" else S.name]
            check(q["index_sha"]==traces.hexdigest(),"Index reconstruction")
            if tag=="S38":check(all(hits[k]==v for k,v in q["exposure"].items()),"Side reconstruction")
    bind(root/"closed.json",dict(registration=reg,key=key,points=scores,exposure=dict(hits),updates=step))

if __name__=="__main__":
    for label in sys.argv[1:]:run(*label.split("-"))
