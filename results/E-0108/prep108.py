"""Replay authenticated index streams through X23 and service samplers. No optimizer step."""
from next108 import *
def boundaries(root):
    data=meta(root/"data.json")
    check(data["ids"]==[t for z in data["shards"] for t in z["ids"]],"Ordering")
    lengths=[]
    for i,c in enumerate(data["shards"]):
        log(root/"shards"/f"{i:03d}.npz",c["sha"])
        lengths.extend(c["lengths"])
    b=np.r_[0,np.cumsum(np.repeat(lengths,8))]
    check(b[-1]==data["states"],"Size")
    return b,data,{v:i for i,v in enumerate(data["ids"])}

def base():
    s=read(pinned(H/"complete.json"))
    log(H/"sampling.json",s["hashes"]["sampling.json"])
    samples=read(H/"sampling.json")
    checkpoints=read(pinned(H/"A-checked.json"))["branches"]["A-old-old"]["budgets"]
    seq=bytearray()
    for path in sorted((H/"runs/A-old-old/generations").glob("*/draws.bin")):
        r=read(path.parent/"receipt.json")
        check(digest(path)==r["draws"],"E107 draws")
        seq.extend(path.read_bytes())
        if r["closed"]:
            b=str(r["step"])
            check(sha(seq)==checkpoints[b]["draws"]==samples["trace"]["A-old-old"]["predicted_cumulative_index_hashes"][b],"Stream")
    check(len(seq)==24576*96*8,"Stream size")
    return np.frombuffer(seq,dtype="<i8").reshape(-1,96),samples
def extra():
    spec=meta(X/"training-registration.json")
    cfg=meta(S/"training-registration.json")
    reg=meta(Q/"registration.json")
    check(spec["original_adam"]==cfg["source_state"]==reg["start_state"]==log(pinned(N/"models/warm/state.pt")) and
        spec["original_weights"]==cfg["source_weights"]==M["W28"]["sha256"]==reg["start_weights"] and
        spec["original_steps"]==8192 and cfg["control"]==spec["original_control"]==log(pinned(Q/"complete.json")) and
        spec["preparer"]==cfg["trainer"]==sha(registered("elite_initializer.py").encode()),"Old inputs")
    w=state(N,"",8192)
    check(spec["bank"]==log(X/"inventory.json") and spec["packer"]==log(X/"pack-registration.json") and
        cfg["bank"]==log(S/"data.json") and cfg["sources"]==log(S/"data-registration.json"),"Extra")
    inv=meta(X/"inventory-registration.json")
    check(inv["baseline"]==log(F/"achieved-goals/train.json") and inv["provenance"]==log(F/"achieved-goals/sources.json") and
        inv["trace"]==log(Z/"result.json") and meta(Z/"registration.json")["weights"]==M["R34"]["sha256"] and
        meta(F/"service-achieved-goals/registration.json")["source_train"]==inv["trace"],"R34 tapes")
    info=read(X/"inventory.json")
    check(info["registration"]==digest(X/"inventory-registration.json"),"Inventory")
    ct=read(Z/"result.json")["labels"]
    for t,h in info["cases"].items():
        x=X/"cases"/(t+".json")
        log(x,h)
        check(read(x)["source"]==ct[t]["tape"]==log(Z/"cases"/(t+".json")),"Tapes")
    target=meta(Q/"data-registration.json")["tasks"]
    keys=[]
    for i,z in enumerate(meta(Q/"data.json")["shards"]):
        p=Q/"data"/f"{i:02d}.npz"
        log(p,z["sha"])
        with np.load(p,allow_pickle=False) as a:keys.extend((a["task"].astype(np.int32)*8+a["orientation"]).tolist())
    bounds=np.flatnonzero(np.r_[True,np.diff(keys)!=0,True])
    check(len(target)==1865 and len(keys)==274184 and len(bounds)==8*len(target)+1,"Old layout")
    fresh=meta(G/"material/confirmed/groups-relabeled.json")
    kept={t["task_id"] for pool in fresh["bank"].values() for t in pool}
    mask=np.array([v not in kept for v in target])
    xb,xdata,xi=boundaries(X)
    sb,sdata,si=boundaries(S)
    choices=[[xi[t] for t in xdata["options"][k]] for k in target]
    by={}
    for t,pairs in sorted(sdata["parents"].items()):
        by.setdefault(FAM[t],[]).append([{a:si[p[a]] for a in ("hard","safe")} for p in pairs])
    options=[by[k] for k in sorted(by)],sb
    xchoose=routine(F/"achieved_diversity_training.py",spec["driver"],"replace_indices",ARMS=("one-extra","all-extra"))
    schoose=routine(F/"service_positive_preparation.py",cfg["code"],"new_indices")
    seq,sampling=base()
    n=sampling["native_rows"]
    m=n+len(keys)
    opt=(None,None,n,None,bounds,choices,xb)
    result={}
    touched={si[k] for k,v in INDEX["service"].items() if v["witness"]}
    for kind,root,step in (("all-extra",X,16384),("safe",S,12288),("hard",S,16384)):
        ck=state(root,kind,32768)
        check(ck["rng"]==sampling["trace"]["A-old-old"]["rng"],"Final RNG "+kind)
        log(root/kind/"models/warm"/str(step)/"weights.pt")
        h=hashlib.sha256()
        for i,z in enumerate(seq,8193):
            if root==X:
                v=xchoose(z,opt,kind)
            else:
                v=z.copy()
                v[-12:]=m+schoose(v,options,kind)
            h.update(v.astype("<i8").tobytes())
            if i==step:prefix=h.hexdigest()
            if i==8193:saved=np.empty((step-8192,96),dtype="<i8")
            if i<=step:saved[i-8193]=v
        end=step-8192
        old_idx=np.searchsorted(bounds[1:],seq[:end,48:]-n,side="right")//8
        selected=saved[:,48:]>=m
        base_disappeared=mask[old_idx]
        used=np.searchsorted((xb if root==X else sb)[1:],saved[:,48:][selected]-m,side="right")//8
        check(all((saved[:,:48]==seq[:end,:48]).flatten()) and len(used)>0,"Wrong draw")
        res=dict(step=step,batches=end,prefix=prefix,all32768=h.hexdigest(),
             native=int(end*48),original_goal_rows=int((~selected).sum()),added=int(selected.sum()),
             original_gone_unreplaced=int((base_disappeared&~selected).sum()),unique_added=int(len(set(used.tolist()))),
             total_disappeared_strata=int(mask.sum()))
        if root==X:res.update(added_on_gone_stratum=int((base_disappeared&selected).sum()))
        else:res.update(via214=int(np.isin(used,list(touched)).sum()),via214_ids=int(len(set(used.tolist())&touched)))
        print(kind,res,flush=True)
        result[kind]=res
    bind(I/"prep.json",dict(script=digest(Path(__file__)),index=digest(I/"witness.json"),sha=LOG,inputs=result,
         limit="Predicted indices from E-0107 exact old packing, historical registrations and matching final RNG. No historical per-update index log. No re-training."))
if __name__=="__main__":extra()
