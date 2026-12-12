"""Перенос между ориентациями карты через связывание весов только при подготовке."""
from pathlib import Path
import sys
import hashlib

import numpy as np
import torch

from protocol import HERE, SEED, course, digest, read
import elite_budget_checkpoint as trainer
import measure
import remaining_native_training as bank
from frontier import probes
from frontier_data import FOLDER
from own_grpo_transfer import transfer
from policy_impl import Navigator, batch, encode
from rotation_probe import transformed, action_map
from replay_leader import replay

OUT = HERE / "orientation-ties"
ARMS = {"free":1, "rot":4, "dihedral":8}
STEPS = (2048,8192,24576)
ONLINE = (1024,4096,16384)
MAPS = np.array([action_map(g%4,g>=4) for g in range(8)])


def plane(n,g):
    # Перестановка индексов исходного квадрата при повороте по часовой стрелке.
    p=np.arange(n*n).reshape(n,n)
    turned=np.rot90(p[:,::-1] if g>=4 else p,-(g%4))
    return np.argsort(turned.ravel())


def channels(n,g,order):
    assert n%order==0
    product=[next(i for i in range(order) if np.array_equal(MAPS[i],MAPS[g,MAPS[j]])) for j in range(order)]
    return (np.arange(0,n,order)[:,None]+product).ravel()


def input_indices(g,order):
    z=np.arange(627)
    sign=np.ones(627,dtype=np.int8)
    ch=channels(32,g,order)
    z[:512]=(16*ch[:,None]+plane(4,g)).ravel()
    z[512:544]=512+ch
    rot=np.eye(2,dtype=int)
    if g>=4: rot[0,0]=-1
    for _ in range(g%4): rot=np.array([[0,-1],[1,0]])@rot
    for i in (544,546):
        z[i:i+2]=i+np.abs(rot).argmax(axis=0)
        sign[i:i+2]=rot.sum(axis=0)
    z[552:615]=552+(7*plane(3,g)[:,None]+np.arange(7)).ravel()
    z[615:623]=615+MAPS[g]
    assert np.array_equal(np.sort(z),np.arange(627))
    return z,sign


def tables(net,order):
    """Каждый коэффициент получает номер общей переменной и знак при смене осей."""
    mats={k:[] for k in net.state_dict()}
    for g in range(order):
        def connect(name,output,inputs=None,kernel=1,sign=None):
            mats[name+".bias"].append((output,np.ones(len(output),dtype=np.int8)))
            ids=(output[:,None,None]*len(inputs)+inputs[None,:,None])*kernel**2+plane(kernel,g)
            s=np.ones(len(inputs),dtype=np.int8) if sign is None else sign
            mats[name+".weight"].append((ids.ravel(),np.broadcast_to(s[None,:,None],ids.shape).ravel()))
        prev=np.arange(9)
        for i,width in enumerate((16,24,32)):
            out=channels(width,g,order)
            connect("layers."+str(i),out,prev,3)
            prev=out
        x,s=input_indices(g,order)
        hidden=channels(128,g,order)
        connect("head.0",hidden,x,sign=s)
        connect("head.2",MAPS[g],hidden)
    for k,t in net.state_dict().items():
        ids,sign=map(np.stack,zip(*mats[k]))
        assert ids.shape==(order,t.numel())
        assert np.all(np.sort(ids,axis=1)==np.arange(t.numel()))
        j=np.arange(t.numel())
        root=ids.min(axis=0)
        signs=sign[ids.argmin(axis=0),j]
        assert np.all(root[ids]==root) and np.all(signs[ids]*sign==signs)
        base,index=np.unique(root,return_inverse=True)
        yield k,base,index.reshape(t.shape),signs.reshape(t.shape)


class Shared(torch.nn.Module):
    """Выгрузка всегда содержит только обычные параметры Navigator."""
    def __init__(self,net,order):
        super().__init__()
        self.values=torch.nn.ParameterList()
        self.keys=[]
        for i,(k,base,indices,sign) in enumerate(tables(net,order)):
            self.keys.append(k)
            self.values.append(torch.nn.Parameter(net.state_dict()[k].flatten()[base].clone()))
            self.register_buffer(f"id{i}",torch.from_numpy(indices.astype(np.int64)),persistent=False)
            self.register_buffer(f"sg{i}",torch.from_numpy(sign.astype(np.float32)),persistent=False)

    def weights(self):
        w={k:v[getattr(self,f"id{i}")]*getattr(self,f"sg{i}") for i,(k,v) in enumerate(zip(self.keys,self.values))}
        # Приведение x,y к центру через смещение первого линейного слоя во всех ветвях.
        w["head.0.bias"]=w["head.0.bias"]-.5*w["head.0.weight"][:,544:546].sum(1)
        return w


def registration():
    return dict(driver=digest(Path(__file__)),train=digest(FOLDER/"train.json"),probe=digest(FOLDER/"probe.json"),
        bank=digest(bank.OUT/"data.json"),evidence=digest(HERE/"orbit39/result.json"),
        code={f:digest(HERE/f) for f in ("rotation_probe.py","remaining_native_training.py","elite_budget_checkpoint.py",
                                        "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        navigator=digest(Path(sys.modules[Navigator.__module__].__file__)), arms=ARMS,steps=STEPS,online=ONLINE,seed=SEED,
        prep=dict(batch=96,T=.25,lr=.0001,device="cuda",source="uniform725",init="scratch"),
        design="Same sampled states from previously certified successful training trajectories and seed. "
               "Same return weighted cross entropy, Adam and center coordinates folded into the bias in every arm. "
               "Share parameter values per rotation orbit (C4), rotation/reflection orbit (D4) or none. "
               "Start each orbit at its first original random coefficient. Non-divisible sides can break symmetry "
               "through the standard 4x4 pooling. No test-time transform. Choose one per arm by native40, d32, "
               "d16, earlier. Export plain Navigator and release all ties in normal G4 x16 GRPO lr 0.000025. "
               "Repeat winning tied arm and free control to peak budget with online seed+1 if above both free "
               "and 39. Stop on verified online dev50.")


def create(arm):
    torch.manual_seed(SEED)
    net=Navigator()
    net.requires_grad_(False)
    return net,Shared(net,ARMS[arm])


def check():
    torch.set_num_threads(1)
    assert read(bank.OUT/"check.json")["data"]==digest(bank.OUT/"data.json")
    rows=read(FOLDER/"train.json")["native"]
    assert all(min(len(t["grid"]),len(t["grid"][0]))>1 for t in rows)
    # Карты с обеими сторонами кратными четырём и остальные проверяются отдельно.
    regular=[t for t in rows if len(t["grid"])%4==len(t["grid"][0])%4==0][:12]
    other=[t for t in rows if t not in regular and (len(t["grid"])%4 or len(t["grid"][0])%4)][:12]
    assert regular and other
    part={}
    for arm,order in ARMS.items():
        net,m=create(arm)
        stats={}
        for label,sample in (("regular",regular),("other",other)):
            views=[]
            for row in sample:
                envs=[course.CourseRide(transformed(row,g%4,g>=4)) for g in range(order)]
                for step in (None,0,3,7):
                    if step is not None:
                        done=[env.step(int(MAPS[g,step]))[1] for g,env in enumerate(envs)]
                        assert len(set(done))==1
                        if done[0]: break
                    views.extend(encode(env.view())for env in envs)
            states=batch(views,"cpu")
            pred=torch.func.functional_call(net,m.weights(),states)
            deployed=Navigator()
            deployed.load_state_dict(m.weights(),strict=True)
            assert torch.equal(pred,deployed(*states))
            aligned=pred.detach().reshape(-1,order,8).gather(2,torch.as_tensor(MAPS[:order])[None].expand(len(views)//order,-1,-1))
            mismatch=(aligned-aligned[:,:1]).abs().max().item()
            if label=="regular":assert mismatch<2e-6,(arm,mismatch)
            stats[label]=dict(rows=len(sample),views=len(views),max_error=mismatch)
        params=sum(v.numel() for v in m.parameters())
        assert params<=sum(v.numel()for v in net.parameters())
        if order==1: assert params==sum(v.numel()for v in net.parameters())
        # Проверить обратный проход по общей переменной через конечную разность.
        activated=[]
        hook=net.head.register_forward_pre_hook(lambda module,x:activated.append(x[0].detach().double()))
        whole=torch.func.functional_call(net,m.weights(),states)
        hook.remove()
        trainer.objective(whole,torch.arange(len(whole))%8,torch.linspace(.85,1.,len(whole))).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        m.zero_grad(set_to_none=True)
        m=m.double()
        head=net.head.double()
        def cost():
            comp={k[5:]:v for k,v in m.weights().items() if k.startswith("head.")}
            q=torch.func.functional_call(head,comp,(activated[0],))
            return trainer.objective(q,torch.arange(len(q))%8,torch.linspace(.85,1.,len(q)).double())
        cost().backward()
        p=m.values[m.keys.index("head.0.weight")]
        i=p.grad.abs().argmax()
        with torch.no_grad():
            h=1e-6
            init=p[i].clone()
            p[i]=init+h
            a=cost()
            p[i]=init-h
            b=cost()
            p[i]=init
            assert abs(float((a-b)/(2*h)-p.grad[i]))<1e-6
        part[arm]=dict(independent=params,gradient=True,tests=stats)
    spec=registration()
    course.register(OUT/"registration.json",spec)
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),parts=part))
    print(part,flush=True)

def train(arm,budget,data,families,bounds,held):
    home=OUT/arm
    folder=home/str(budget)
    stamp=digest(OUT/"registration.json")
    config=dict(arm=arm,budget=budget,registration=stamp)
    if (folder/"summary.json").exists():
        s=read(folder/"summary.json")
        assert s["config"]==config and s["weights"]==digest(folder/"weights.pt")
        return s
    course.register(folder/"config.json",config)
    net,shared=create(arm)
    net=net.cuda()
    shared=shared.cuda()
    opt=torch.optim.Adam(shared.parameters(),lr=.0001)
    rng=np.random.default_rng(SEED)
    trace=hashlib.sha256(b"E103/slots").digest()
    n,total=0,0.
    state=home/"state.pt"
    if state.exists():
        ck=torch.load(state,map_location="cpu",weights_only=False)
        assert ck["registration"]==stamp and ck["arm"]==arm and ck["step"]<=budget
        shared.load_state_dict(ck["shared"])
        opt.load_state_dict(ck["adam"])
        rng.bit_generator.state=ck["rng"]
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state(ck["cuda"])
        n,total,trace=ck["step"],ck["total"],ck["trace"]
    start=n
    while n<budget:
        ids=bank.sample(rng,families,bounds,"uniform725")[0]
        trace=hashlib.sha256(trace+ids.astype("<i8").tobytes()).digest()
        def get(key,dtype):
            return torch.as_tensor(data[key][ids],device="cuda",dtype=dtype)
        x=(get("grids",torch.uint8),get("geometry",torch.long),get("local",torch.float32))
        q=torch.func.functional_call(net,shared.weights(),x)
        loss=trainer.objective(q,get("action",torch.long),get("reward",torch.float32))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(shared.parameters(),1.,error_if_nonfinite=True)
        if n==start: previous=[p.detach().clone() for p in shared.parameters()]
        opt.step()
        if n==start:
            assert q.is_cuda and all(p.is_cuda for p in shared.parameters())
            assert any(not torch.equal(p,t) for p,t in zip(shared.parameters(),previous))
        n+=1
        total+=float(loss.detach())
        if n%128==0:
            tmp=state.with_suffix(".tmp")
            torch.save(dict(arm=arm,registration=stamp,shared=shared.state_dict(),adam=opt.state_dict(),
                            cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),rng=rng.bit_generator.state,
                            step=n,total=total,trace=trace),tmp)
            tmp.replace(state)
            if (HERE/"verified-target.json").exists():raise RuntimeError("Target already verified")
    path=folder/"weights.pt"
    with torch.inference_mode():
        net.load_state_dict(shared.weights(),strict=True)
        net.eval()
        if not path.exists():course.trainer.freeze(net,path)
        saved=torch.load(path,map_location="cuda",weights_only=True)["state"]
        assert all(torch.equal(value,saved[k])for k,value in net.state_dict().items())
        s=measure.measure(net,path,folder)
    probe=probes(folder,path,held)
    s.update(config=config,step=n,mean_loss=total/n,probe=probe,trace=trace.hex(),device="cuda")
    if arm!="free": assert s["trace"]==read(OUT/"free"/str(n)/"summary.json")["trace"]
    course.register(folder/"summary.json",s)
    measure.event(folder,"elite-donor-measured",dict(dev=s["dev"],stage=s["stage"],held_native=probe["native"]["wins"],updates=n,weights=s["weights"]))
    if s["dev"]>=35:
        with torch.inference_mode():replay(folder)
    return s


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists():return
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    course.register(OUT/"registration.json",registration())
    assert read(OUT/"check.json")["registration"]==digest(OUT/"registration.json")
    data,families,bounds=bank.load()
    held=read(FOLDER/"probe.json")
    points=[]
    for step in STEPS:
        for arm in ARMS:
            p=train(arm,step,data,families,bounds,held)
            points.append(dict(arm=arm,step=step,dev=p["dev"],stage=p["stage"],weights=p["weights"],trace=p["trace"],
                               **{k:p["probe"][k]["wins"] for k in ("native","d32","d16")}))
        assert len({p["trace"] for p in points if p["step"]==step})==1
    del data
    nominees={a:max((p for p in points if p["arm"]==a),key=lambda p:(p["native"],p["d32"],p["d16"],-p["step"])) for a in ARMS}
    course.register(OUT/"nominations.json",dict(points=points,nominees=nominees))
    out={}
    def one(a,b,seed):
        step=nominees[a]["step"]
        origin=f"ties-{a}-{step}"
        p=transfer(origin,OUT/a/str(step),[b],seed)[0]
        folder=f"runs/grpo-g4-{origin}-s{seed}-elite-transfer/{b}"
        assert read(HERE/folder/"summary.json")["config"]["source_weights"]==nominees[a]["weights"]
        out[a,b,seed]=dict(arm=a,step=step,seed=seed,folder=folder,**p)
        return (HERE/"verified-target.json").exists()
    for b in ONLINE:
        for arm in ARMS:
            if one(arm,b,SEED):return
    better=[p for (a,b,seed),p in out.items()if a!="free" and p["dev"]>max(39,out["free",b,seed]["dev"])]
    if better:
        best=max(better,key=lambda p:(p["dev"],p["stage"],-p["budget"]))
        for b in ONLINE:
            for a in ("free",best["arm"]):
                if one(a,b,SEED+1):return
            if b==best["budget"]:break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),outcomes=list(out.values())))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    else:main()
