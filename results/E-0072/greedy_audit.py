import argparse
from collections import Counter

from branch import gradient_loss
from common import (BANK, RUN, BlindView, MOVES, Policy, admitted, append, environment,
                    initial, np, output, read, torch, write)


def audit(arm):
    out = output("A-GREEDY-"+arm)
    m = initial()
    m.adjust.cuda()
    opt = torch.optim.AdamW(m.adjust.parameters(),lr=.001,weight_decay=0)
    bank = read(admitted(BANK))
    folders = [RUN/(s+"-"+arm) for s in ("A01p","A01t")]
    episodes = [e for d in folders for e in read(d/"episodes.jsonl")]
    stats = [r for d in folders for r in read(d/"updates.jsonl")]
    assert len(episodes) == 8*len(stats) == 768
    counts = Counter()
    checked = []
    max_error = 0.
    for k, s in enumerate(stats):
        u = k+1
        assert s["update"] == u
        opt.zero_grad()
        roots = []
        for r in episodes[8*k:8*u]:
            assert r["update"] == u and r["name"] == bank[r["i"]]["name"]
            if not r["choices"]:
                counts["no_fork"] += 1
                continue
            scene = environment(bank[r["i"]])
            for a in r["episode"]["moves"][:r["root"]]:
                scene.step(MOVES[int(a)])
            policy = Policy(m)
            x, ids, prob = policy.distribution(BlindView.observe(scene.view))
            policy.features.cache_clear()
            policy.future.calculate.cache_clear()
            assert ids.tolist() == [b["first"] for b in r["branches"]]
            err = float(np.max(np.abs(prob - r["probabilities"])))
            max_error = max(max_error, err)
            if err > 2e-6:
                write(out/"divergence.json", dict(update=u,name=r["name"],error=err))
                raise ValueError("root probabilities diverged")
            x = torch.as_tensor(x, device="cuda")
            a = torch.as_tensor(ids, device="cuda")
            q = torch.tensor([b["reward"] for b in r["branches"]], dtype=torch.float32, device="cuda")
            j = ids.tolist().index(r["sampled_action"])
            z = m(x).index_select(0,a)/.8
            (gradient_loss(z,q,j,r["choices"],arm)/8).backward()
            roots.append((r,x,a,int(ids[prob.argmax()])))
        torch.nn.utils.clip_grad_norm_(m.adjust.parameters(),1.)
        opt.step()
        with torch.no_grad():
            for r,x,a,old in roots:
                new = int(a[m(x).index_select(0,a).argmax()])
                changed = int(old != new)
                counts["roots"] += 1
                counts["changed"] += changed
                counts["different_success"] += int(r["different_success"])
                counts["different_reward"] += int(r["different_reward"])
                append(out/"roots.jsonl",dict(update=u,name=r["name"],step=r["root"],choices=r["choices"],
                       old=old,new=new,changed=changed,different_success=r["different_success"],
                       different_reward=r["different_reward"]))
        if u in (24,48,96):
            state = torch.load(folders[1]/f"rl-{u:03}.pt", weights_only=True,map_location="cpu")
            err = max(float((v.detach().cpu()-state["adjust."+n]).abs().max()) for n,v in m.adjust.named_parameters())
            append(out/"checkpoints.jsonl",dict(update=u,max_error=err))
            if err > 2e-6:
                raise ValueError("archived checkpoint diverged")
            checked.append(u)
    write(out/"result.json",dict(counts=counts,checked=checked,max_probability_error=max_error,
          conditional_covariance_trace_sum=sum(v["covariance_trace_sum"] for v in stats)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm",choices=("A","S"))
    torch.set_num_threads(1)
    audit(parser.parse_args().arm)
