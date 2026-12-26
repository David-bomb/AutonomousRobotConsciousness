"""Two physical members per arm with conditionally independent action streams."""
import argparse
import math
from time import perf_counter

from common import RUN, TRAIN, append, drive, dump, model, np, panels, read, rows, sha, start, torch
from policy_impl import PublicEncoder

ARMS = ("joint", "own")


def witness(net, i, examples):
    if not examples:
        return 0., None
    x = torch.as_tensor(np.asarray([r[2] for r in examples]), device="cuda")
    with torch.no_grad():
        after = net.members[i](x, i == 0).sigmoid().cpu().numpy()
    before = np.asarray([r[3] for r in examples])
    diff = np.abs(after - before)
    k = int(diff.argmax())
    return float(diff[k]), dict(id=examples[k][0], t=examples[k][1], before=float(before[k]), after=float(after[k]))


def main(phase):
    out = start(phase)
    assert torch.cuda.is_available()
    split = panels()
    rl_names = set(split["rl"])
    byname = {r["name"]:r for r in rows(TRAIN) if r["name"] in rl_names}
    initial = RUN / "CP-LOCK/initial.pt"
    assert sha(initial) == read(initial.parent/"manifest.json")["initial"]
    nets = {arm:model(initial) for arm in ARMS}
    optimizer = {}
    for arm, net in nets.items():
        net.members.cuda()
        optimizer[arm] = [torch.optim.Adam(head.parameters(), lr=.006) for head in net.members]
    encoder = PublicEncoder(nets["joint"].source)
    K, first = 4, 1
    if phase == "CP-T":
        pilot = read(RUN/"CP-P/pilot.json")
        assert pilot["admitted"]
        K, first = pilot["K"], 5
        for arm, net in nets.items():
            state = torch.load(RUN/f"CP-P/{arm}-resume.pt", weights_only=True, map_location="cpu")
            net.members.load_state_dict(state["members"])
            for optim, saved in zip(optimizer[arm], state["optimizers"]):
                optim.load_state_dict(saved)
    admitted = {arm:[False,False] for arm in ARMS}
    timings = []
    for batch in range(first, K+1):
        t0 = perf_counter()
        selected = np.random.default_rng(np.random.SeedSequence([79002,batch])).choice(split["rl"], 8, replace=False)
        old = {a:[[p.detach().clone() for p in head.parameters()] for head in n.members] for a,n in nets.items()}
        for arm in ARMS:
            for optim in optimizer[arm]:
                optim.zero_grad(set_to_none=True)
        probes = {arm:[[],[]] for arm in ARMS}
        for j, name in enumerate(selected):
            for arm, net in nets.items():
                pair = []
                for i in range(2):
                    rng = np.random.default_rng(np.random.SeedSequence([79003,batch,j,i]))
                    tag = f"{batch:03}-{j}-{arm}-{i}"
                    result, decisions = drive(out, tag, byname[name], encoder, net, member=i, noise=rng, shared={})
                    pair.append((result, decisions))
                returns = [row["success"] for row,_ in pair]
                coeff = []
                for i, (row, decisions) in enumerate(pair):
                    weight = (returns[i]-.5) * ((1-returns[1-i]) if arm=="joint" else 1.)
                    coeff.append(weight)
                    if not decisions:
                        continue
                    probes[arm][i].extend((row["id"], tick, x, prob) for x,_,tick,prob in decisions)
                    if weight:
                        x = torch.as_tensor(np.stack([v[0] for v in decisions]), device="cuda")
                        choices = torch.as_tensor([v[1] for v in decisions], device="cuda", dtype=x.dtype)
                        logits = net.members[i](x, i==0)
                        sign = 2*choices - 1
                        log_prob = torch.nn.functional.logsigmoid(sign * logits)
                        (-weight/8 * log_prob.sum()).backward()
                append(out/"pairs.jsonl", dict(batch=batch, slot=j, name=str(name), arm=arm, outcomes=returns,
                                            weights=coeff, decisions=[len(data) for _,data in pair]))
        for arm, net in nets.items():
            for i, head in enumerate(net.members):
                norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(),1.))
                optimizer[arm][i].step()
                weight_delta = max(float((a-b).detach().abs().max()) for a,b in zip(head.parameters(),old[arm][i]))
                delta, seen = witness(net, i, probes[arm][i])
                if norm > 0 and min(weight_delta, delta) > 1e-7:
                    admitted[arm][i] = True
                append(out/"updates.jsonl", dict(batch=batch,arm=arm,member=i,grad_norm=norm,param_delta=weight_delta,
                       physical_delta=delta,witness=seen,device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_reserved()))
                assert all(math.isfinite(v) for v in (norm,weight_delta,delta))
        assert torch.cuda.max_memory_reserved()<=.45*1024**3
        if batch in (4,K):
            for arm, net in nets.items():
                torch.save(net.state_dict(), out/f"{arm}.pt")
                if phase=="CP-P":
                    torch.save(dict(members=net.members.state_dict(),optimizers=[op.state_dict() for op in optimizer[arm]]),
                               out/f"{arm}-resume.pt")
        timings.append(perf_counter()-t0)
        append(out/"time.jsonl", dict(batch=batch, seconds=timings[-1]))
    if phase=="CP-P":
        s = float(np.mean(timings[1:]))
        budget = min(192, max(4,4+8*math.floor(4200/(8*s))))
        dump(out/"pilot.json", dict(admitted=all(all(v) for v in admitted.values()), member_checks=admitted,
                                   mean_seconds=s, K=budget, seconds_per_batch=timings))
    elif K==4:
        for arm in ARMS:
            (out/f"{arm}.pt").write_bytes((RUN/f"CP-P/{arm}.pt").read_bytes())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase",choices=["CP-P","CP-T"])
    main(cli.parse_args().phase)
