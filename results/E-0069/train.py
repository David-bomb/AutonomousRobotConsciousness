import argparse
import numpy as np
import torch
from common import append,dump,level,model,read,RUN,start,subset,TRAIN
from episodes import drive
from policy_impl import Policy
from stocks import outcome,probability,sample,thresholds


def chunks(decisions):
    for i in range(0,len(decisions),256):
        yield [torch.as_tensor(np.stack(z),device="cuda") for z in zip(*decisions[i:i+256])]


def score(net,decisions):
    parameters = tuple(net.head.parameters())
    gradient = torch.zeros(sum(p.numel() for p in parameters),device="cuda")
    before = []
    for f,p,m,a,t in chunks(decisions):
        logits = net(f,p,m)/.7
        logp = logits.log_softmax(-1).gather(1,a[:,None]).flatten()
        parts = torch.autograd.grad(logp.sum(),parameters)
        gradient += torch.cat([z.flatten() for z in parts])
        before.append(logits.detach().softmax(-1).gather(1,a[:,None]).flatten().cpu().numpy())
    return gradient,np.concatenate(before) if before else np.empty(0)


@torch.no_grad()
def witness(net,probes):
    maximum = 0.
    found = None
    for identifier,decisions,old in probes:
        j = 0
        for f,p,m,a,t in chunks(decisions):
            new = (net(f,p,m)/.7).softmax(-1).gather(1,a[:,None]).flatten().cpu().numpy()
            delta = np.abs(new-old[j:j+len(new)])
            k = int(delta.argmax())
            if delta[k]>maximum:
                maximum = float(delta[k])
                found = dict(id=identifier,t=int(t[k]),action=int(a[k]),before=float(old[j+k]),after=float(new[k]))
            j += len(new)
    return maximum,found


def train_arm(out,batch,arm,net,opt,panel,groups,bank):
    params = tuple(net.head.parameters())
    start_weights = torch.cat([p.detach().flatten() for p in params]).clone()
    total = torch.zeros_like(start_weights)
    probes = []
    gradients = []
    for item in range(6):
        family = sorted(groups)[((batch-1)*6+item)%len(groups)]
        map_rng = np.random.default_rng([69002,batch,item])
        name = groups[family][int(map_rng.integers(len(groups[family])))]
        row = bank[name]
        lev = level(row)
        uniforms = np.random.default_rng([69003,batch,item]).random(8*len(lev.grid)*len(lev.grid[0]))
        identifier = f"{arm}-{batch:02}-{item}"
        ordinary,seq0 = drive(out,identifier+"-native",lev,actor=Policy(net),noise=uniforms,measure=True)
        rich,seq1 = drive(out,identifier+"-rich",lev,actor=Policy(net),noise=uniforms,measure=True,stocks=(100,100))
        assert ordinary["moves"]==rich["moves"][:ordinary["steps"]]
        assert outcome(rich["events"],lev.fuel,lev.health,rich["status"])==(ordinary["status"],ordinary["steps"])
        laws = panel[name]["laws"]
        th = thresholds(rich)
        integral = probability(laws,th)
        drawn = sample(laws,[69004,batch,item])
        z = int(th is not None and all(x>=y for x,y in zip(drawn,th)))
        single_status,single_steps = outcome(rich["events"],*drawn,rich["status"])
        assert z==int(single_status=="SUCCESS")
        s0,old0 = score(net,seq0)
        s1,old1 = score(net,seq1)
        probes.extend([(ordinary["id"],seq0,old0),(rich["id"],seq1,old1)])
        native = .5*(ordinary["success"]-.5)*s0
        expected = native+.5*integral*s1
        single = native+.5*z*s1
        total += expected if arm=="integral" else single
        gradients.append(torch.stack([native,expected,single]).cpu().numpy())
        stock_var = integral*(1-integral)
        grad_trace = stock_var*float(s1.double().square().sum())/4
        append(out/"examples.jsonl",dict(batch=batch,item=item,arm=arm,name=name,
               native=ordinary["id"],rich=rich["id"],stock=drawn,threshold=th,integral=integral,sample=z,
               sampled_terminal=single_status,sampled_steps=single_steps,real_success=ordinary["success"],
               rich_success=rich["success"],actions_native=len(seq0),actions_rich=len(seq1),
               native_steps=ordinary["steps"],rich_steps=rich["steps"],stock_variance=stock_var,
               gradient_trace_reduction=grad_trace,rich_score_norm_sq=float(s1.double().square().sum())))
    opt.zero_grad()
    index = 0
    for parameter in params:
        size = parameter.numel()
        parameter.grad = -total[index:index+size].reshape_as(parameter)/6
        index += size
    norm = torch.nn.utils.clip_grad_norm_(params,1.).item()
    opt.step()
    delta = (torch.cat([p.detach().flatten() for p in params])-start_weights).abs().max().item()
    dp,point = witness(net,probes)
    np.save(out/f"grad-{arm}-{batch:02}.npy",np.stack(gradients))
    append(out/"updates.jsonl",dict(arm=arm,batch=batch,gradient_norm=norm,weight_delta=delta,
                                   probability_delta=dp,witness=point,device=str(total.device),
                                   peak_reserved=torch.cuda.max_memory_reserved()))
    return min(delta,dp)>1e-7


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("ST69-P","ST69-T"))
    phase = parser.parse_args().phase
    out = start(phase)
    panel = {r["name"]:r for r in read(RUN/"ST69-LAW/laws.jsonl")}
    groups = {f:[n for n,r in panel.items() if r["family"]==f] for f in sorted({r["family"] for r in panel.values()})}
    bank = subset(TRAIN,panel.keys())
    initial = torch.load(RUN/"ST69-00/initial.pt",weights_only=True,map_location="cpu")
    arms = {}
    for arm in ("integral","single"):
        net = model()
        net.load_state_dict(initial)
        net.head.cuda()
        opt = torch.optim.Adam(net.head.parameters(),lr=.004)
        if phase=="ST69-T":
            saved = torch.load(RUN/"ST69-P"/f"{arm}-continue.pt",weights_only=True,map_location="cpu")
            net.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
        arms[arm]=(net,opt)
    passed = {arm:False for arm in arms}
    for batch in range(1,5) if phase=="ST69-P" else range(5,25):
        for arm,(net,opt) in arms.items():
            passed[arm] |= train_arm(out,batch,arm,net,opt,panel,groups,bank)
            if batch in (8,16,24):
                torch.save(net.state_dict(),out/f"{arm}-{batch:02}.pt")
    if phase=="ST69-P":
        if all(passed.values()):
            for arm,(net,opt) in arms.items():
                torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict()),out/f"{arm}-continue.pt")
        dump(out/"pilot.json",passed)


if __name__=="__main__":
    main()
