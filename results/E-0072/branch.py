import time
from common import *


def sample_case(m,row,bank_index,verify):
    # Each stream is independent of the realized native trajectory and its length.
    streams=[np.random.default_rng(np.random.SeedSequence([72003,bank_index,k])) for k in range(4)]
    movement,reservoir,suffix,gradient=streams
    suffix_seed=int(suffix.integers(0,2**62))
    p=Policy(m);e=environment(row);moves=[];n=0;root=None
    while e.status is Status.RUNNING:
        x,ids,prob=p.distribution(BlindView.observe(e.view))
        if len(ids)>1:
            n+=1
            if reservoir.integers(n)==0:root=(clone(e),tuple(moves),x,ids,prob)
        a=draw(ids,prob,movement);e.step(MOVES[a]);moves.append(a)
    r=dict(i=bank_index,name=row["name"],family=row["family"],choices=n,episode=record(e,moves),suffix_seed=suffix_seed)
    if root is None:return r,None
    start,prefix,x,ids,prob=root;before=signature(start);branches=[];qs=[]
    for a0 in ids:
        child=clone(start);a=int(a0);child.step(MOVES[a]);tail=[a]
        rnd=np.random.default_rng(suffix_seed)
        while child.status is Status.RUNNING:
            _,options,pvals=p.distribution(BlindView.observe(child.view))
            a=draw(options,pvals,rnd);child.step(MOVES[a]);tail.append(a)
        actual=record(child,(*prefix,*tail))
        if signature(start)!=before:raise ValueError("source changed after branch")
        if verify:
            fresh=environment(row)
            for a in prefix:fresh.step(MOVES[a])
            if signature(fresh)!=before:raise ValueError("source differs from independent replay")
            independent=Policy(m);fresh.step(MOVES[int(a0)])
            shadow_rng=np.random.default_rng(suffix_seed)
            for a in tail[1:]:
                _,choices,weights=independent.distribution(BlindView.observe(fresh.view))
                if draw(choices,weights,shadow_rng)!=a:raise ValueError("cold policy changed the branch")
                fresh.step(MOVES[a])
            if signature(fresh)!=signature(child):raise ValueError("suffix differs from independent replay")
            independent.features.cache_clear();independent.future.calculate.cache_clear()
        qs.append(actual["reward"]);branches.append(dict(first=int(a0),**actual))
    j=draw(np.arange(len(ids)),prob,gradient)
    r.update(root=len(prefix),probabilities=prob.tolist(),sampled_action=int(ids[j]),branches=branches,
             different_success=len({b["success"] for b in branches})>1,
             different_reward=len(set(qs))>1,verified=bool(verify))
    p.features.cache_clear();p.future.calculate.cache_clear()
    return r,(x,ids,np.asarray(qs),j,n)


def gradient_loss(logits,values,j,n,arm):
    prob=logits.softmax(-1)
    if arm=="A":return -n*(prob*values).sum()
    base=(prob.detach()*values).sum()
    return -n*(values[j]-base)*logits.log_softmax(-1)[j]


def maths(out):
    checked=0
    for n in (1,3,7):
        for size in (2,3,4):
            for q in (np.ones(size),np.linspace(-.1,1,size),np.arange(size)[::-1].copy()):
                a=torch.linspace(-1,.8,size,requires_grad=True,dtype=torch.float64)
                values=torch.tensor(q,dtype=torch.float64)
                expected=torch.autograd.grad(gradient_loss(a,values,0,n,"A"),a)[0]
                sample=[torch.autograd.grad(gradient_loss(a,values,j,n,"S"),a)[0] for j in range(size)]
                assert torch.allclose(a.detach().softmax(-1)@torch.stack(sample),expected,atol=1e-12)
                checked+=1
    # One action stops; the other makes a second decision possible.
    a=torch.tensor([.3,-.6],dtype=torch.float64,requires_grad=True)
    p=a.sigmoid();full=p[0]*(.4+.6*p[1])+(1-p[0])*.2
    truth=torch.autograd.grad(full,a)[0]
    local0=torch.stack((p[0]*(1-p[0])*(.4+.6*p[1]-.2),0*p[1]))
    local1=torch.stack((0*p[0],.6*p[1]*(1-p[1])))
    actual=(1-p[0])*local0+p[0]*2*(local0/2+local1/2)
    assert torch.allclose(truth,actual,atol=1e-12)
    for count in range(1,13):
        survival=[1.]
        for k in range(2,count+1):survival=[s*(1-1/k) for s in survival]+[1/k]
        assert np.allclose(survival,np.full(count,1/count))
    # The native signature includes the memory container's contents, stocks and most recent command.
    row=dict(name="fork",grid=["A..F","...B","R..."],fuel=10,health=10)
    e=environment(row);e.step(MOVES[1]);origin=signature(e)
    for seq in ([0,1],[2,1,1],[3,2]):
        v=clone(e);fresh=environment(row);fresh.step(MOVES[1])
        for a in seq:
            if v.status is not Status.RUNNING:break
            v.step(MOVES[a]);fresh.step(MOVES[a])
        assert signature(e)==origin and signature(v)==signature(fresh)
    x=torch.zeros(8,64);x[[1,4,6],62]=torch.tensor([.5,.25,.25]);x[1,58]=1
    model=initial()
    assert model(x).isfinite().nonzero().flatten().tolist()==[1,4,6] and int(model(x).argmax())==1
    write(out/"result.json",dict(gradients=checked,variable_horizon_gradient=truth.tolist(),reservoir_lengths=12,
                                 native_clones=3,proposals=3))


def train(out,pilot,arm):
    torch.set_num_threads(1);m=initial();m.adjust.cuda()
    opt=torch.optim.AdamW(m.adjust.parameters(),lr=.001,weight_decay=0)
    bank=read(admitted(BANK));ids=split();start=1
    if pilot:count=6
    else:
        count=json.loads((RUN/"A01-budget/result.json").read_text())["updates"]
        if not count:raise ValueError("insufficient duration envelope")
        state=torch.load(RUN/f"A01p-{arm}"/"resume.pt",map_location="cpu",weights_only=True)
        m.load_state_dict(state["model"]);opt.load_state_dict(state["opt"]);start=state["u"]+1
    for u in range(start,count+1):
        start_time=time.perf_counter();old=[p.detach().clone() for p in m.adjust.parameters()];checks=[]
        opt.zero_grad();var=0.;verified=False;informative=0
        for i in ids[8*(u-1):8*u]:
            r,item=sample_case(m,bank[i],i,pilot and not verified)
            append(out/"episodes.jsonl",dict(update=u,**r))
            if item is None:continue
            verified=True
            x,actions,q,j,n=item;device="cuda"
            x=torch.as_tensor(x,device=device);a=torch.as_tensor(actions,device=device)
            q=torch.as_tensor(q,device=device,dtype=torch.float32)
            logits=m(x).index_select(0,a)/.8;prob=logits.detach().softmax(-1)
            (gradient_loss(logits,q,j,n,arm)/8).backward()
            # Conditional trace of the covariance in the distinct-action logit coordinates.
            with torch.no_grad():
                centered=q-(prob*q).sum()
                estim=n*centered[:,None]*(torch.eye(len(a),device=device)-prob[None,:])
                mean=prob@estim
                var+=float((prob[:,None]*(estim-mean).square()).sum())
            checks.append((x,a,prob));informative+=int(r["different_reward"])
        grad=float(torch.nn.utils.clip_grad_norm_(m.adjust.parameters(),1.));opt.step()
        with torch.no_grad():
            dw=max(float((p-q).abs().max()) for p,q in zip(m.adjust.parameters(),old))
            changes=[((m(x).index_select(0,a)/.8).softmax(-1)-b).abs().max() for x,a,b in checks]
            dp=max(map(float,changes),default=0.)
        peak=torch.cuda.max_memory_reserved()
        append(out/"updates.jsonl",dict(update=u,seconds=time.perf_counter()-start_time,informative=informative,
                                       roots=len(checks),covariance_trace_sum=var,weights=dw,physical_probability=dp,
                                       gradient=grad,device="cuda",gpu=torch.cuda.get_device_name(),peak=peak))
        if peak>.45*1024**3:raise ValueError("device budget exceeded")
        if not pilot and u in (count//4,count//2,count):torch.save(m.state_dict(),out/f"rl-{u:03}.pt")
        if pilot and min(dw,dp)>0:break
        if pilot and u==6:
            write(out/"closed.json",dict(reason="no physical update"));return
    torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),u=u),out/"resume.pt")


def budget(out):
    timings=[]
    for arm in ("A","S"):
        folder=RUN/("A01p-"+arm)
        if not (folder/"resume.pt").is_file():raise ValueError("pilot gate pending")
        timings.append(np.mean([r["seconds"] for r in read(folder/"updates.jsonl")]))
    unit=max(timings);n=next((v for v in (192,96,48,24) if 1.4*unit*v<=3600),0)
    write(out/"result.json",dict(updates=n,pilot_mean=timings,estimated_seconds=n*1.4*unit))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("A-MATH","A-LOCK","A01p","A01t","A01-budget"))
    p.add_argument("--arm",choices=("A","S"));args=p.parse_args()
    if (args.tag in ("A01p","A01t"))!=(args.arm is not None):p.error("arm is required only for training")
    out=output(args.tag+("-"+args.arm if args.arm else ""));torch.set_num_threads(1)
    if args.tag=="A-MATH":maths(out)
    elif args.tag=="A-LOCK":lock(out)
    elif args.tag=="A01-budget":budget(out)
    else:train(out,args.tag=="A01p",args.arm)
