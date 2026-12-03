from common import KEYS, RUNS, device_info, initial, load_net, log, np, physical, read, save, start_cuda, tensors, torch, update_delta
from episodes import episode


def cpu_state(net):
    return {k:v.detach().cpu() for k,v in net.state_dict().items()}


def parameters(net):
    return [p for p in net.parameters() if p.requires_grad]


def vector(net):
    return torch.nn.utils.parameters_to_vector(parameters(net)).detach().clone()


def dataset(paths):
    parts=[]
    counts=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as d:
            parts.append([d[k] for k in KEYS])
            counts.extend(d["counts"].tolist())
    return [np.concatenate(v) for v in zip(*parts)],np.asarray(counts)


def imitate(out,pilot):
    start_cuda()
    paths=[RUNS/"TB01p/pilot.npz"]
    if not pilot:
        paths.append(RUNS/"TB01d/fit.npz")
    data,counts=dataset(paths)
    if not len(data[4]):
        raise ValueError("No successful teacher examples")
    n=len(data[4])
    idx=np.arange(n)
    kind_valid=data[2][idx,:,data[4]].any(-1)
    overlap=(data[3][idx,:,data[4]] & data[5]).any(-1)
    save(out/"support.json",dict(n=n,kind_valid=int(kind_valid.sum()),physical_valid=int((kind_valid&overlap).sum()),
              excluded=np.flatnonzero(~(kind_valid&overlap)).tolist(),invalid_type=np.flatnonzero(~kind_valid).tolist()))
    offsets=np.r_[0,np.cumsum(counts)]
    active=np.flatnonzero(counts)
    torch.manual_seed(3602)
    rng=np.random.default_rng(3602)
    net=initial().cuda()
    opt=torch.optim.Adam(parameters(net),lr=.002)
    panel=tensors([v[:min(n,128)] for v in data[:4]],"cuda")
    initial_vector=vector(net)
    before=physical(net,panel)
    denominator=[0,0]
    for u in range(1,(10 if pilot else 400)+1):
        maps=rng.choice(active,96)
        ids=rng.integers(offsets[maps],offsets[maps+1])
        x,prior,valid,guard,k,goal,_=tensors([v[ids] for v in data],"cuda")
        t,m=net(x,prior,valid,guard)
        ix=torch.arange(len(k),device=k.device)
        k=k.long()
        typ=valid[ix,:,k].any(-1)
        target=guard[ix,:,k] & goal
        eligible=typ & target.any(-1)
        losses=[]
        if typ.any():
            losses.append(torch.nn.functional.cross_entropy(t[typ],k[typ]))
        if eligible.any():
            raw=m[ix,k][eligible].log_softmax(-1)
            losses.append(-raw.masked_fill(~target[eligible],-1.e4).logsumexp(-1).mean())
        if not losses:
            raise RuntimeError("Empty minibatch")
        loss=sum(losses)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters(net),2.,error_if_nonfinite=True)
        opt.step()
        denominator[0]+=int(typ.sum())
        denominator[1]+=int(eligible.sum())
        if u in (1,10,100,200,300,400):
            change=update_delta(before,physical(net,panel),initial_vector,net)
            log(out/"updates.jsonl",dict(update=u,loss=float(loss.detach()),**change,
                                          type_examples=denominator[0],direction_examples=denominator[1]))
            if u==1 and not (change["weight_delta"]>0 and change["changed_prob"]>0):
                raise RuntimeError("Teacher pilot did not change physical probabilities")
    torch.save(cpu_state(net),out/"final.pt")
    return dict(**device_info(),samples=n,nonempty_maps=len(active),type_examples=denominator[0],direction_examples=denominator[1])


def reinforce(out,phase,pool,groups):
    start_cuda()
    torch.manual_seed(3604)
    rng=np.random.default_rng(3603)
    pilot=phase=="TB03p"
    net=load_net(RUNS/("TB02/final.pt" if pilot else "TB03p/step-01.pt")).cuda()
    opt=torch.optim.Adam(parameters(net),lr=.001)
    if not pilot:
        rng.bit_generator.state=read(RUNS/"TB03p/rng.json")
        opt.load_state_dict(torch.load(RUNS/"TB03p/adam.pt",weights_only=True,map_location="cuda"))
    with np.load(RUNS/"TB01p/pilot.npz") as d:
        panel=tensors([d[k][:128] for k in KEYS[:4]],"cuda")
    for u in (range(1,2) if pilot else range(2,11)):
        weights=out/f"before-{u:02}.pt"
        torch.save(cpu_state(net),weights)
        tasks=[(str(n),weights,True,int(rng.integers(2**32))) for n in
               rng.choice([n for n,_ in groups["rl"]],size=16,replace=False)]
        results=list(pool.imap(episode,tasks))
        rewards=np.array([r["reward"] for r,_ in results])
        advantages=rewards-rewards.mean()
        before=physical(net,panel)
        start=vector(net)
        opt.zero_grad()
        for (r,arrays),adv in zip(results,advantages,strict=True):
            log(out/"episodes.jsonl",dict(**r,update=u))
            types=np.frombuffer(r["types"].encode(),np.uint8).astype(np.int64)-48
            actions=np.frombuffer(r["moves"].encode(),np.uint8).astype(np.int64)-48
            for lo in range(0,r["steps"],256):
                block=slice(lo,lo+256)
                k,a=tensors((types[block],actions[block]),"cuda")
                index=torch.arange(len(k),device=k.device)
                t,m=net(*tensors([v[block] for v in arrays],"cuda"))
                lp=(t/.75).log_softmax(-1)[index,k]+(m[index,k]/.75).log_softmax(-1)[index,a]
                (-lp.sum()*(float(adv)/(16*r["steps"]))).backward()
        norm=torch.nn.utils.clip_grad_norm_(parameters(net),1.,error_if_nonfinite=True)
        opt.step()
        change=update_delta(before,physical(net,panel),start,net)
        log(out/"updates.jsonl",dict(update=u,mean_reward=float(rewards.mean()),success=int(sum(r["success"] for r,_ in results)),
                                      gradient=float(norm),**change,**device_info()))
        torch.save(cpu_state(net),out/f"step-{u:02}.pt")
        if u==1 and not (change["weight_delta"]>0 and change["changed_prob"]>0):
            raise RuntimeError("RL pilot did not change physical probabilities")
    save(out/"rng.json",rng.bit_generator.state)
    torch.save(opt.state_dict(),out/"adam.pt")
    return dict(**device_info(),episodes=16 if pilot else 144)
