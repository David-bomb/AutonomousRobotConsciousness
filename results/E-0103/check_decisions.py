"""Проверка точного градиента на восьми командах и фактических нативных продолжений."""
from pathlib import Path
import torch

from action_returns import OUT, cases
from decision_course import decision_loss, panel
from policy_impl import Navigator
from protocol import DONORS, HERE, course, digest, read


def main():
    torch.manual_seed(103225)
    torch.set_num_threads(1)
    z=torch.randn(1,8,dtype=torch.float64,requires_grad=True)
    logp=z.log_softmax(1)
    old=logp.detach()
    outcomes=torch.rand(4,8,dtype=torch.float64)
    actions=torch.arange(8).repeat(4)[None]
    rewards=outcomes.reshape(1,-1)
    loss,_=decision_loss(logp,old,actions,rewards,True)
    grad=torch.autograd.grad(loss,z,retain_graph=True)[0]
    probs=old.exp()
    mean=(probs*outcomes.mean(0)).sum()
    std=(probs*((outcomes-mean)**2).mean(0)).sum().sqrt()
    expected=-(logp.exp()*outcomes.mean(0)).sum()/(std+1e-4)
    reference=torch.autograd.grad(expected,z,retain_graph=True)[0]
    error=(reference-grad).abs().max().item()
    assert error<1e-12
    uniform=torch.full_like(z,-torch.log(torch.tensor(8.,dtype=torch.float64)))
    shifted=(z+.7).log_softmax(1)
    l1,_=decision_loss(shifted,uniform,actions,rewards,True)
    l2,_=decision_loss(shifted,uniform,actions,rewards,False)
    assert abs(float((l1-l2).detach()))<1e-12
    for level in (0.,.8573,1.):
        flat,_=decision_loss(shifted,old,actions,torch.full_like(rewards,level),True)
        assert float(flat.detach())==0. and not torch.autograd.grad(flat,z,retain_graph=True)[0].count_nonzero()
    net=Navigator().eval()
    net.load_state_dict(torch.load(DONORS["grpo"],map_location="cpu",weights_only=True)["state"])
    sample=cases(6)
    replayed=commands=0
    for r,c in sample[:4]:
        existing=read(OUT/"probe"/(c["id"]+".json"))
        with torch.inference_mode():
            observed,records=panel(net,r,c,103222,True,"cpu")
            assert records==existing["records"]
            assert max(abs(x-y) for x,y in zip(observed[0].old,existing["old_logp"],strict=True))<1e-6
            picked,alt=panel(net,r,c,103777,False,"cpu")
            assert all(p.reward==t["actual_return"] and len(p)==len(t["commands"]) for p,t in zip(picked,alt,strict=True))
            assert len({p.action for p in picked})<=8
        replayed+=len(records)
        commands+=sum(x["steps"] for x in records)
    course.register(OUT/"check-v2.json",dict(driver=digest(HERE/"decision_course.py"),script=digest(Path(__file__)),
        max_gradient_error=error,matched_rides=replayed,commands=commands,zero_advantage="Zero gradient for any identical group of returns; explicitly checked 0, .8573 and 1.",
        uniform="Sampled and importance-weighted formulas coincide for the same actions under uniform old policy."))
    print("Maximum gradient error",error,"matching native rides",replayed,"commands",commands,flush=True)


if __name__=="__main__":
    main()
