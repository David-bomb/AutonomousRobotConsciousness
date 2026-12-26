"""Сверка градиента дробной GPU-реализации с формулой GRPO на синтетических логитах."""
from random import Random
from types import SimpleNamespace
from unittest.mock import patch

import torch

import group_update as candidate
from protocol import HERE, course, digest


def test(adv):
    lengths=(1,3,7,2)
    total=sum(lengths)
    scores=torch.linspace(-.9,.85,total,dtype=torch.float64,requires_grad=True)
    offsets=torch.linspace(-.6,.68,total,dtype=torch.float64)
    old=scores.detach()+offsets
    paths=[]
    index=0
    for length in lengths:
        paths.append([(i,0,float(old[i])) for i in range(index,index+length)])
        index+=length
    ratios=(scores-old).exp().split(lengths)
    terms=[torch.minimum(r*a,r.clamp(.8,1.2)*a).mean() for r,a in zip(ratios,adv)]
    reference=-sum(terms)/len(terms)
    reference_grad,=torch.autograd.grad(reference,scores)
    expected_clip=float((((scores-old).exp()<.8)|((scores-old).exp()>1.2)).double().mean())
    gradients=[]
    def clear(set_to_none):
        assert set_to_none
        scores.grad=None
    def logps(learner,rows):
        ids=[r[0] for r in rows]
        return scores[ids], old[ids]
    def capture(learner):
        gradients.append(scores.grad.detach().clone())
        return float(scores.grad.norm())
    learner=SimpleNamespace(cfg={"batch":5},optim=SimpleNamespace(zero_grad=clear),rng=Random(103109))
    with patch.object(candidate,"logps",logps),patch.object(candidate,"update",capture):
        results=candidate.fit_group(learner,paths,adv,"grpo")
    assert len(gradients)==len(results)==2
    loss_error=max(abs(s[0]-float(reference.detach())) for s in results)
    grad_error=max(float((g-reference_grad).abs().max()) for g in gradients)
    clip_error=max(abs(s[1]-expected_clip) for s in results)
    assert loss_error<1e-12 and grad_error<1e-12 and clip_error<1e-6
    return dict(loss_error=loss_error,gradient_error=grad_error,clip_error=clip_error,adam_calls=len(results))


def main():
    report=dict(source=digest(HERE/"group_update.py"),check=digest(HERE/"check_group_update.py"),
                mixed=test((1.7,-.8,0.,-.9)),zero=test((0.,0.,0.,0.)),lengths=[1,3,7,2],minibatch=5)
    course.register(candidate.OUT/"check.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()
