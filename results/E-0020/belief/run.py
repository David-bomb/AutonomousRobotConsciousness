"""Registered train/dev runs for the four B initializations and a single selected RL arm."""
import argparse
import json
import sys
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/"results/E-0018")]
from policy_impl import Network, Policy
import torch
import numpy as np
from policy import MOVES, BlindView
from maze.environment import Environment, Status
sys.path.append(str(HERE.parent/"itinerary"))
from train import bank, append, sha, evaluate


def update(net, opt, groups, rng, out, index):
    original = {k:v.detach().clone() for k,v in net.named_parameters()}
    opt.zero_grad()
    panel = []
    for family, members in groups.items():
        _, level = members[int(rng.integers(len(members)))]
        env, policy = Environment(level), Policy(net)
        choices = []
        while env.status is Status.RUNNING:
            x,p = policy.encoder.encode(BlindView.observe(env.view))
            with torch.no_grad():
                logits = net(torch.from_numpy(x).cuda(),torch.from_numpy(p).cuda())
                probs = (logits/.85).softmax(-1).cpu().numpy().astype(float)
            a = int(rng.choice(8,p=probs/probs.sum()))
            choices.append((x,p,a))
            env.step(MOVES[a])
        success = int(env.status is Status.SUCCESS)
        reward = success-.002*min(env.steps,100)
        append(out/"train.jsonl",dict(update=index,name=level.title,family=family,
            success=success,status=env.status.name,reward=reward,steps=env.steps,
            moves="".join(str(a) for _,_,a in choices)))
        for start in range(0,len(choices),256):
            xs,ps,actions = zip(*choices[start:start+256])
            x = torch.from_numpy(np.stack(xs)).cuda()
            p = torch.from_numpy(np.stack(ps)).cuda()
            a = torch.tensor(actions,device="cuda")
            logits = net(x,p)
            if not start:
                panel.append((x[:16],p[:16],logits[:16].detach()))
            logp = (logits/.85).log_softmax(-1).gather(1,a[:,None]).sum()
            (-(reward-.5)*logp/len(groups)).backward()
    norm = float(torch.nn.utils.clip_grad_norm_(net.parameters(),2.))
    opt.step()
    with torch.no_grad():
        change = {k:float((v-original[k]).abs().max()) for k,v in net.named_parameters()}
        changes = [(net(x,p)-old).abs().max().item() for x,p,old in panel]
        flips = sum(int((net(x,p).argmax(-1)!=old.argmax(-1)).sum()) for x,p,old in panel)
    stats = dict(index=index,grad_norm=norm,weights=change,logits=max(changes),flips=flips,
        device=str(next(net.parameters()).device),gpu=torch.cuda.get_device_name(),
        peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
    append(out/"updates.jsonl",stats)
    if index==1 and (not max(change.values()) or not max(changes)):
        raise RuntimeError("no demonstrated RL update")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run",choices=("B00a","B00b","B00c","B00d","B01","B02"))
    args = parser.parse_args()
    out = HERE/"runs"/args.run
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(20372)
    torch.set_num_threads(1)
    rng = np.random.default_rng(20372)
    append(out/"meta.jsonl", dict(run=args.run,start=time.time(),seed=20372,torch=str(torch.__version__),
           code={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),HERE/"policy_impl.py",
                 HERE.parent/"itinerary/train.py",ROOT/"results/E-0018/policy.py")}))
    if args.run.startswith("B00"):
        net = Network("abcd".index(args.run[-1]))
        torch.save(net.state_dict(),out/"initial.pt")
        evaluate(bank("dev"),net,out,"dev")
        return
    baselines = []
    for mode in "abcd":
        folder = HERE/"runs"/("B00"+mode)
        row = json.loads((folder/"scores.jsonl").read_text())
        baselines.append(((-row["success"],row["successful_steps"],mode),folder))
    winner = min(baselines)[1]
    net = Network().cuda()
    net.load_state_dict(torch.load(winner/"initial.pt",map_location="cuda",weights_only=True))
    opt = torch.optim.Adam(net.parameters(),lr=.015)
    cases = bank("train")
    groups = {f:[c for c in cases if c[0]==f] for f in sorted({c[0] for c in cases})}
    start,end=1,2
    if args.run=="B02":
        saved = torch.load(HERE/"runs/B01/resume.pt",map_location="cuda",weights_only=False)
        net.load_state_dict(saved["net"])
        opt.load_state_dict(saved["opt"])
        rng.bit_generator.state=saved["rng"]
        start,end=2,18
    best = None
    for index in range(start,end):
        update(net,opt,groups,rng,out,index)
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/"resume.pt")
        if args.run=="B02" and index-1 in (4,8,16):
            chk = Network()
            chk.load_state_dict(net.state_dict())
            tag = f"rl-{index-1:02}"
            torch.save(chk.state_dict(),out/(tag+".pt"))
            row = evaluate(bank("dev"),chk,out,tag)
            rank=(row["success"],-row["successful_steps"])
            if best is None or rank>best:
                best=rank
                torch.save(chk.state_dict(),out/"frozen.pt")


if __name__=="__main__":
    main()
