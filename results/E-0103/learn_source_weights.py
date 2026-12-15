"""Подобрать коэффициенты смешивания трёх GRPO по реально вознаграждённым учебным действиям."""
from pathlib import Path
import sys
import numpy as np
import torch

import elite_initializer as elite
from frontier import probes
from frontier_data import FOLDER
import measure
from own_grpo_transfer import transfer
from policy_impl import Navigator, batch, encode
from protocol import HERE, SEED, course, digest, read
from replay_leader import replay
from service_source_transfer import OUT as MIX

OUT = HERE/"learn-source-weights"
ARMS = ("whole","modules")
STEPS = (32,128,512,2048)
ONLINE = (4096,16384,65536,131072)
KEYS = ("ancestor","broad","service")


def register():
    selection=read(MIX/"screen.json")
    assert selection["nominee"]=="three"
    source=read(MIX/"registration.json")
    spec=dict(driver=digest(Path(__file__)),mix=digest(MIX/"screen.json"),sources=source["sources"],
              weights=source["weights"],fixed=digest(MIX/"candidates/three/weights.pt"),
              data=digest(elite.OUT/"data.json"),bank=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
              seed=SEED,device="cuda",prep=STEPS,online=ONLINE,lr=.02,batch=96,
              design="Start exactly at the independently replayed equal mixture of the three named online policies. "
              "Freeze each source tensor. Learn only two independent softmax logits globally or two for each of the "
              "three existing modules (all convolutions, hidden affine, output affine). The third logit is fixed at zero. "
              "Xavier weights or expert actions are not used. Single loss is native return-weighted action cross-entropy "
              "at temperature .25, on the same original 428-map successful native archive with all eight valid orientations. "
              "Use identical 96-example draws by family, parent, orientation and time in both arms. Adam lr .02 on mixing "
              "coefficients only. Export ordinary single Navigator at 32/128/512/2048 updates; holdout native40, d32, d16, "
              "then lower preparation budget chooses each nominee. Freeze before dev. Transfer each to standard G4/16-start "
              "GRPO on the same released course and seed as the fixed mean. Compare both to that exact fixed-mean control "
              "through 65536; extend the best and the fixed mean through 131072. If new net >34 and beats fixed at matched "
              "budget, repeat both from saved initializers on the second seed. All return counts are genuine native rides.")
    course.register(OUT/"registration.json",spec)
    return spec


def block(name):
    if name.startswith("layers."): return 0
    if name.startswith("head.0."): return 1
    assert name.startswith("head.2.")
    return 2


def stack_sources(spec,device):
    states=[]
    for k in KEYS:
        p=HERE/spec["sources"][k]/"weights.pt"
        assert digest(p)==spec["weights"][k]
        states.append(torch.load(p,map_location="cpu",weights_only=True)["state"])
    return {k:torch.stack([s[k] for s in states]).to(device=device,dtype=torch.float64) for k in states[0]}


def merged(states,coeff):
    alpha=torch.cat((coeff,torch.zeros_like(coeff[:,:1])),dim=1).softmax(1)
    result={}
    for name,value in states.items():
        w=alpha[block(name) if len(alpha)>1 else 0]
        result[name]=(value[0]*w[0]+value[1]*w[1]+value[2]*w[2]).float()
    return result,alpha


def check():
    torch.set_num_threads(1)
    spec=register()
    states=stack_sources(spec,"cpu")
    target=torch.load(MIX/"candidates/three/weights.pt",map_location="cpu",weights_only=True)["state"]
    net=Navigator().eval()
    net.load_state_dict(target)
    by={}
    for r in read(FOLDER/"train.json")["native"]: by.setdefault(r["family"],r)
    xs=batch([encode(course.CourseRide(r).view()) for r in by.values()],"cpu")
    policy=net(*xs)
    actions=policy.argmax(1).detach()
    reward=torch.ones(len(actions))
    grad=torch.autograd.grad(elite.objective(policy,actions,reward),tuple(net.parameters()))
    named=dict(zip((n for n,_ in net.named_parameters()),grad,strict=True))
    errors={}
    for arm in ARMS:
        coeff=torch.zeros((1 if arm=="whole" else 3,2),dtype=torch.float64,requires_grad=True)
        params,alpha=merged(states,coeff)
        assert all(torch.equal(params[n],v) for n,v in target.items())
        logits=torch.func.functional_call(net,params,xs)
        assert torch.equal(logits,policy)
        got,=torch.autograd.grad(elite.objective(logits,actions,reward),coeff)
        expected=torch.zeros_like(coeff)
        for n,v in states.items():
            idx=block(n) if arm=="modules" else 0
            for j in (0,1):
                expected[idx,j]+=((v[j]-v.mean(0))*named[n].double()).sum()/3
        err=float((got-expected).abs().max())
        assert err<1e-7 and torch.isfinite(got).all() and got.abs().max()>0
        errors[arm]=err
    course.register(OUT/"check.json",dict(code=spec["driver"],equal_start_bitwise=True,
                    native_start_states=len(actions),chain_rule_error=errors,independent_parameters=[2,6]))
    print("Synthesis gradients checked",errors,flush=True)


def prepare(arm,b,data,families,bounds,states,held,spec):
    root=OUT/arm
    folder=root/str(b)
    root.mkdir(exist_ok=True,parents=True)
    folder.mkdir(exist_ok=True)
    receipt=folder/"selection-score.json"
    if receipt.exists():
        score=read(receipt)
        assert digest(folder/"weights.pt")==score["weights"]
        return score
    net=Navigator().eval().cuda().requires_grad_(False)
    coeff=torch.zeros((1 if arm=="whole" else 3,2),dtype=torch.float64,device="cuda",requires_grad=True)
    adam=torch.optim.Adam([coeff],lr=spec["lr"])
    rng=np.random.default_rng(SEED)
    step,total=0,0.
    state=root/"optimizer.pt"
    sha=digest(OUT/"registration.json")
    if state.exists():
        ck=torch.load(state,map_location="cpu",weights_only=False)
        assert ck["registration"]==sha and ck["arm"]==arm and ck["step"]<=b
        with torch.no_grad(): coeff.copy_(ck["coeff"])
        adam.load_state_dict(ck["adam"])
        rng.bit_generator.state=ck["rng"]
        step,total=ck["step"],ck["total"]
    while step<b:
        ids=elite.draw(rng,families,bounds)
        xs=tuple(torch.as_tensor(data[k][ids],device="cuda",dtype=t) for k,t in
                 (("grids",torch.uint8),("geometry",torch.long),("local",torch.float32)))
        params,_=merged(states,coeff)
        q=torch.func.functional_call(net,params,xs)
        loss=elite.objective(q,torch.as_tensor(data["action"][ids],device="cuda",dtype=torch.long),
                              torch.as_tensor(data["reward"][ids],device="cuda",dtype=torch.float32))
        adam.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([coeff],1.,error_if_nonfinite=True)
        adam.step()
        total+=float(loss.detach())
        step+=1
        if step%64==0 or step==b:
            tmp=state.with_suffix(".tmp")
            torch.save(dict(registration=sha,arm=arm,step=step,total=total,coeff=coeff.detach().cpu(),adam=adam.state_dict(),
                            rng=rng.bit_generator.state),tmp)
            tmp.replace(state)
    with torch.no_grad():
        params,alpha=merged(states,coeff)
        net.load_state_dict(params)
        path=folder/"weights.pt"
        if not path.exists(): course.trainer.freeze(net,path)
        frozen=torch.load(path,map_location="cuda",weights_only=True)["state"]
        assert all(torch.equal(v,frozen[k]) for k,v in params.items())
    scores=probes(folder,path,held)
    result=dict(arm=arm,step=b,weights=digest(path),alpha=alpha.tolist(),loss=total/step,
                **{k:scores[k]["wins"] for k in ("native","d32","d16")})
    course.register(receipt,result)
    print("Learned source weights",arm,b,result["native"],result["d32"],result["alpha"],flush=True)
    return result


def main():
    if (HERE/"verified-target.json").exists() or (OUT/"complete.json").exists(): return
    spec=register()
    assert torch.cuda.is_available() and spec["driver"]==read(OUT/"check.json")["code"]
    assert (MIX/"complete.json").exists()
    torch.set_num_threads(1)
    states=stack_sources(spec,"cuda")
    data,families,bounds=elite.load()
    held=read(FOLDER/"probe.json")
    scores=[prepare(arm,b,data,families,bounds,states,held,spec) for b in STEPS for arm in ARMS]
    del data,states
    selected={a:max((r for r in scores if r["arm"]==a),key=lambda r:(r["native"],r["d32"],r["d16"],-r["step"])) for a in ARMS}
    course.register(OUT/"nominations.json",dict(scores=scores,selected=selected))
    folders={"fixed":MIX/"candidates/three",**{a:OUT/a/str(r["step"]) for a,r in selected.items()}}
    for a in ARMS:
        f=folders[a]
        p=f/"weights.pt"
        if not (f/"summary.json").exists():
            net=Navigator().eval().cuda()
            net.load_state_dict(torch.load(p,map_location="cuda",weights_only=True)["state"])
            with torch.inference_mode(): r=measure.measure(net,p,f)
            course.register(f/"summary.json",dict(r,config=dict(budget=selected[a]["step"])))
        replay(f)
    points=[]
    def point(a,b,seed):
        name="selected-source-synthesis" if a=="fixed" else "learned-source-"+a
        r=transfer(name,folders[a],(b,),seed)[0]
        points.append(dict(arm=a,seed=seed,**r))
        return (HERE/"verified-target.json").exists()
    for b in ONLINE[:3]:
        for a in folders:
            if point(a,b,SEED): return
    rank=lambda r:(r["dev"],r["stage"],-r["budget"])
    strong=max((r for r in points if r["arm"]!="fixed" and r["budget"]==ONLINE[2]),key=rank)["arm"]
    for a in ("fixed",strong):
        if point(a,ONLINE[-1],SEED): return
    control={r["budget"]:r["dev"] for r in points if r["arm"]=="fixed"}
    gains=[r for r in points if r["dev"]>max(34,control[r["budget"]])]
    if gains:
        best=max(gains,key=rank)
        for b in ONLINE:
            for a in ("fixed",best["arm"]):
                if point(a,b,SEED+1): return
            if b==best["budget"]: break
    course.register(OUT/"complete.json",dict(registration=digest(OUT/"registration.json"),points=points))


if __name__=="__main__":
    if sys.argv[1:]==["--check"]: check()
    else: main()
