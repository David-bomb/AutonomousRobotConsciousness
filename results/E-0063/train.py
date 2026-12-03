import argparse
import numpy as np
import torch
from common import append,dump,model,RUN,splits,start
from episodes import episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=("IV03p","IV03t"))
    phase = parser.parse_args().phase
    out = start(phase,63003)
    initial = torch.load(RUN/"IV01/initial.pt",weights_only=True,map_location="cpu")
    control,net = model(),model()
    control.load_state_dict(initial)
    net.load_state_dict(initial)
    net.head.cuda()
    opt = torch.optim.Adam(net.head.parameters(),lr=.004)
    rng = np.random.default_rng(63003)
    cohorts = splits()
    rows = cohorts["fit"]+cohorts["temp"]
    groups = {f:[r for r in rows if r["family"]==f] for f in sorted({r["family"] for r in rows})}
    fixed = {}
    before = 0
    if phase=="IV03t":
        saved = torch.load(RUN/"IV03p/continue.pt",weights_only=False,map_location="cpu")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        rng.bit_generator.state = saved["rng"]
        before = saved["batch"]
    for batch in range(before+1, 5 if phase=="IV03p" else 25):
        opt.zero_grad()
        start_weights = torch.cat([p.detach().flatten() for p in net.head.parameters()]).clone()
        probes = []
        for i in range(8):
            family = rng.choice(list(groups))
            row = groups[family][int(rng.integers(len(groups[family])))]
            name = row["name"]
            if name not in fixed:
                base,_ = episode(row,control,"conditional",verify_initial=True)
                append(out/"controls.jsonl",base)
                fixed[name] = base
            r,samples = episode(row,net,"conditional",rng=rng)
            advantage = r["reward"]-fixed[name]["reward"]
            append(out/"sampled.jsonl",dict(batch=batch,item=i,advantage=advantage,reward_control=fixed[name]["reward"],
                                           active=len(samples),**r))
            if samples:
                f,p,m,acts,times = [torch.as_tensor(np.stack(z),device="cuda") for z in zip(*samples)]
                logits = net(f,p,m)/.7
                loss = -advantage*logits.log_softmax(-1).gather(1,acts[:,None]).sum()/8
                loss.backward()
                probes.append((f,p,m,logits.detach().softmax(-1),times,name))
        norm = torch.nn.utils.clip_grad_norm_(net.head.parameters(),1.).item()
        opt.step()
        with torch.no_grad():
            end = torch.cat([p.flatten() for p in net.head.parameters()])
            delta = (end-start_weights).abs().max().item()
            delta_p = 0.
            witness = None
            for f,p,m,old,times,name in probes:
                new = (net(f,p,m)/.7).softmax(-1)
                diff = (new-old).abs()
                t,a = divmod(int(diff.argmax()),8)
                if diff[t,a].item()>delta_p:
                    delta_p = diff[t,a].item()
                    witness = dict(name=name,t=int(times[t]),action=a,p_before=old[t,a].item(),p_after=new[t,a].item())
        append(out/"updates.jsonl",dict(batch=batch,gradient_norm=norm,weight_delta=delta,probability_delta=delta_p,
                                        probe=witness,device=str(end.device),peak_reserved=torch.cuda.max_memory_reserved()))
        if phase=="IV03p" and min(delta,delta_p)>1e-7:
            torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,batch=batch),
                       out/"continue.pt")
            return
        if batch in (8,16,24):
            torch.save(net.state_dict(),out/f"step-{batch:02}.pt")
    if phase=="IV03p":
        dump(out/"stop.json",dict(reason="no_verified_physical_update"))


if __name__=="__main__":
    main()
