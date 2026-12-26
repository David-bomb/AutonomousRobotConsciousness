import importlib.util
import numpy as np
import torch
from torch.nn import functional as F
from common import append,dump,model,read,sha,splits,start,RUN,ROOT
from metrics import diagnostic,metrics
from policy_impl import Policy


def main():
    out = start("IV01",63002)
    net = model()
    rng = np.random.default_rng(63002)
    behavior = net.behavior.cuda()
    opt = torch.optim.Adam(behavior.parameters(),lr=.003)
    def data(group):
        pack = np.load(RUN/"IV00"/f"{group}.npz")
        return torch.from_numpy(pack["x"]),torch.from_numpy(pack["y"])
    x,y = data("fit")
    for epoch in range(1,9):
        order = rng.permutation(len(y))
        total = 0.
        for i in range(0,len(order),256):
            ix = order[i:i+256]
            scores = behavior(x[ix].cuda()).squeeze(-1)
            loss = F.cross_entropy(scores,y[ix].cuda())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()*len(ix)
        append(out/"epochs.jsonl",dict(epoch=epoch,n=len(y),nll=total/len(y)))
    behavior.cpu().eval()
    @torch.no_grad()
    def raw(group):
        x,y = data(group)
        return torch.cat([behavior(z).squeeze(-1) for z in x.split(256)]),y
    scores,y = raw("temp")
    temperatures = (.5,1.,2.)
    losses = [F.cross_entropy(scores/t,y).item() for t in temperatures]
    chosen = temperatures[int(np.argmin(losses))]
    net.temperature.fill_(chosen)
    torch.save(net.state_dict(),out/"initial.pt")
    scores,y = raw("held")
    dump(out/"behavior.json",dict(calibration_temperatures=temperatures,calibration_nll=losses,
         temperature=chosen,held_commands=len(y),held_command_accuracy=(scores.argmax(-1)==y).float().mean().item(),
         held_command_nll=F.cross_entropy(scores/chosen,y).item(),weights_sha256=sha(out/"initial.pt")))
    decoder = ROOT/"results/E-0054/c00-audit/check.py"
    assert sha(decoder)=="b9e2bc5fd53166a6da818ca077906aa9130ab4e144b10df038eec8a11001eb8a"
    spec = importlib.util.spec_from_file_location("fixed_tape_observations",decoder)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    held = splits()["held"]
    tapes = read(RUN/"IV00/held.jsonl")
    assert [r["name"] for r in held]==[r["name"] for r in tapes] and len(held)==100
    for r,tape in zip(held,tapes):
        actor = Policy(net)
        states,end = module.decode(r,tape["moves"])
        assert end==(tape["status"],tape["refuels"],tape["repairs"])
        ds = []
        for t,v in enumerate(states[:-1]):
            _,_,_,base,info = actor.encode(v)
            assert base==int(tape["moves"][t])
            if info is not None:
                ds.append(diagnostic(t,v,states[t-1],info,True,False))
        record = dict(name=r["name"],family=r["family"],steps=tape["steps"],diagnostics=ds)
        append(out/"held-signs.jsonl",record)
        append(out/"held-per-map.jsonl",dict(name=r["name"],metrics=metrics([record]).get("all",{})))
    dump(out/"held-summary.json",metrics(read(out/"held-signs.jsonl")))


if __name__=="__main__":
    main()
