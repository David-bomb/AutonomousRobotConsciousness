"""Frozen sampling and loss from E-0103. Explicit distinct native and extra banks."""
from hashlib import blake2b
from pathlib import Path
import zipfile
import numpy as np
from core107 import (H,G,DONOR,OUT,N,Q,F,MARK,ZIP,MAN,read,sha,pack,digest,pinned,select,check,bind,decode,
                     SEED,SITES,LATER,SPLIT)
NAMES=("old","new")
W_NAMES=("W-old","W-new")
A_NAMES=tuple(f"A-{n}-{g}" for n in NAMES for g in NAMES)
TRAIN=H/"registration.json"
WIDTH=96
CHUNK=128
FILES=("archive107.py","core107.py","prepare107.py","fitting107.py","store107.py","train107.py","assess107.py","check107.py")
def registration():
    code={n:digest(H/n) for n in FILES}
    data=read(H/"packed.json")
    check(data["archive"]==MARK and data["code"]==code["prepare107.py"] and data["support"]==code["core107.py"],"Data source")
    for k,item in data["banks"].items():
        check(item["sha"]==digest(H/"banks"/k/"manifest.json"),"Bank manifest")
        if k.endswith("old"):check(item["all_historical_arrays_exact"],"Unverified old bank")
    return dict(study="E-0107",archive=ZIP,manifest=MARK,code=code,packed=digest(H/"packed.json"),
        device=read(pinned(G/"registration.json"))["device"],initial=MAN["donor"],mode="strict CUDA, same frozen D25, never restore its optimizer",
        seed=SEED,T=.25,lr=.0001,clip=1.,native_updates=SITES,achieved_cumulative=LATER,group=CHUNK,
        batch=WIDTH,native_arms=W_NAMES,mixed_arms=A_NAMES,primary=[8192,24576],
        sampling="historical family -> parent -> [achieved goal] -> orientation -> step; replacement, 96 or 48+48",
        objective="mean terminal_return * cross_entropy(logits / 0.25, action)",
        replacement="same first exposure groups, 960/960. new native 413, new reached goals 1933",
        dev=digest(pinned(SPLIT)),evaluation="dev E-0018 only, greedy, all matched budgets after each training stage, no ranking",
        deviations="fixed grid through 32768 to include A26 and compare the last historical state. No conditional extensions, cold, native-more, probe, stage or online selection.",
        checks="before A: verify both W starts, replay each sampler, state SHA, net, Adam, RNG, draw order, losses and W dev")
def registered():
    check(TRAIN.is_file() and TRAIN.read_bytes()==pack(registration()),"Registration mismatch")
    return digest(TRAIN)

def selections():
    import torch
    with zipfile.ZipFile(OUT/"before-w28-a26.zip") as z:
        source=z.read("registered/elite_initializer.py")
    check(sha(source)==read(pinned(N/"registration.json"))["driver"]==read(pinned(Q/"registration.json"))["preparer"],"W code")
    draw,obj=select(source.decode("utf8"),["draw","objective"],dict(np=np,F=torch.nn.functional,BATCH=WIDTH))
    mixed,column=select(pinned(F/"achieved_elite.py").read_text("utf8"),["draw_mixed","Column"],
                        dict(np=np,base_draw=draw,blake2b=blake2b))
    return draw,obj,mixed,column

def bank(key,arrays=True):
    path=H/"banks"/key
    meta=read(path/"manifest.json")
    check(digest(path/"manifest.json")==read(H/"packed.json")["banks"][key]["sha"] and
          meta["layout"]==digest(path/"ids.json") and meta["key"]==key,"Layout")
    goal=key.startswith("goal")
    index_name="task" if goal else "parent"
    layout=read(path/"ids.json")
    check([k[0] for k in layout]==sorted({k[0] for k in layout}) and len(layout)==meta["tasks"],"IDs")
    fam={}
    for i,(_,par,family) in enumerate(layout):
        if goal:fam.setdefault(family,{}).setdefault(par,[]).append(i)
        else:fam.setdefault(family,[]).append(i)
    choices=[[m[p] for p in sorted(m)] for _,m in sorted(fam.items())] if goal else [v for k,v in sorted(fam.items())]
    size=meta["rows"]
    keys=np.empty(size,dtype=np.int32)
    pos=0
    data={}
    for i,spec in enumerate(meta["shards"]):
        file=path/f"{i:02}.npz"
        check(digest(file)==spec["file"],"Shard changed")
        end=pos+spec["states"]
        with np.load(file,allow_pickle=False) as z:
            keys[pos:end]=z[index_name].astype(np.int32)*8+z["orientation"]
            if arrays:
                for k in z.files:
                    if k in (index_name,"orientation"):continue
                    a=z[k]
                    if k not in data:data[k]=np.empty((size,*a.shape[1:]),dtype=a.dtype)
                    data[k][pos:end]=a
        pos=end
    edges=np.flatnonzero(np.r_[True,keys[1:]!=keys[:-1],True])
    check(pos==size and np.array_equal(keys[edges[:-1]],np.arange(8*len(layout))) and
          (np.ptp(np.diff(edges).reshape(-1,8),axis=1)==0).all(),"Orientation order")
    return data,choices,edges

class Stream:
    def __init__(self,label,arrays=True):
        check(label in W_NAMES+A_NAMES,"Unknown branch")
        self.label=label
        self.extra=label.startswith("A-")
        self.start=8192 if self.extra else 0
        self.budgets=LATER if self.extra else SITES
        self.draw,self.objective,self.mixed,column=selections()
        self.native="native-"+label.split("-")[1]
        data,self.families,self.edges=bank(self.native,arrays)
        self.n=int(self.edges[-1])
        self.data=data
        self.goal=""
        if self.extra:
            self.goal="goal-"+label.split("-")[2]
            extra,self.nested,self.offsets=bank(self.goal,arrays)
            if arrays:
                self.data={k:column(v,extra["packed_grid" if k=="grids" else k],k=="grids") for k,v in data.items()}
    def sample(self,rng):
        if self.extra:
            return self.mixed(rng,self.families,self.edges,self.n,self.nested,self.offsets)
        return self.draw(rng,self.families,self.edges)
    def budget(self,step):
        return next(v for v in self.budgets if step<=v)
    def objective_step(self,torch,net,adam,idx):
        def tensor(k,dtype):return torch.as_tensor(self.data[k][idx],dtype=dtype,device="cuda")
        logits=net(tensor("grids",torch.uint8),tensor("geometry",torch.long),tensor("local",torch.float32))
        loss=self.objective(logits,tensor("action",torch.long),tensor("reward",torch.float32))
        adam.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        adam.step()
        return float(loss.detach())
