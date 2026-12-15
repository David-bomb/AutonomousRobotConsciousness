"""Сверка KL и её градиента на всех действиях, в том числе при нулевом преимуществе."""
from pathlib import Path
import torch

from anchored_grpo import OUT, criterion
from objectives import token_loss
from protocol import HERE, course, digest


def main():
    gen=torch.Generator().manual_seed(103119)
    z=torch.randn(6,8,dtype=torch.float64,generator=gen,requires_grad=True)
    ref=torch.randn(6,8,dtype=torch.float64,generator=gen).log_softmax(1)
    idx=torch.tensor([1,4,0,6,2,7])
    logs=z.log_softmax(1)
    picked=logs[torch.arange(6),idx]
    old=picked.detach()+torch.tensor([-.6,.51,-.1,.12,.8,0.],dtype=z.dtype)
    adv=z.new_tensor([1.,-1.,0.,.54,-.7,0.])
    weights=z.new_tensor([.4,.4,1.3,1.3,1.3,1.3])
    base,base_clip=token_loss("grpo",picked,old,adv,weights,1.)
    old_grad,=torch.autograd.grad(base,z)
    errors={}
    for beta in (0.,.05,.2):
        actual,clip=criterion(z,ref,idx,old,adv,weights,beta)
        grad,=torch.autograd.grad(actual,z)
        p=logs.detach().exp()
        delta=logs.detach()-ref
        kl=(p*delta).sum(1)
        expected_loss=base.detach()+beta*(weights*kl).mean()
        expected_grad=old_grad+beta*weights[:,None]/len(idx)*p*(delta-kl[:,None])
        error=float((grad-expected_grad).abs().max())
        assert error<1e-12 and abs(float(actual.detach()-expected_loss))<1e-12 and torch.equal(clip,base_clip)
        assert not beta or torch.count_nonzero(grad[adv==0])
        errors[str(beta)]=error
    zero,_=criterion(z,logs.detach(),idx,old,adv*0,weights,.2)
    zero_grad,=torch.autograd.grad(zero,z)
    assert float(zero.detach().abs())<1e-14 and float(zero_grad.abs().max())<1e-14
    out=dict(source=digest(HERE/"anchored_grpo.py"),reference=digest(HERE/"objectives.py"),check=digest(Path(__file__)),
             gradient_errors=errors,identical_policy_loss=float(zero.detach()),identical_policy_gradient=float(zero_grad.abs().max()),
             zero_advantage_ref_gradient=True,all_eight_actions=True)
    course.register(OUT/"check.json",out)
    print(out,flush=True)


if __name__=="__main__":
    main()
