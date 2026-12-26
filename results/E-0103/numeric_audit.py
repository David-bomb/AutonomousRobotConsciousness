"""Дополнительные проверки границ клиппинга и полного обновления GRPO с G=4."""
import math
import torch

from protocol import HERE, SEED, course, digest, read, save
from measure import initialize
from objectives import advantages, fit, sequence_term, token_loss
from runtime import encode


def gradients_at_bounds():
    results = {}
    for method, lo, hi in (("grpo",.8,1.2),("sapo",.8,1.2),("dapo",.8,1.28),
                           ("dcpo",.5+.5*math.sqrt(.2),.5+.5*math.sqrt(2.)),("gspo",.9997,1.0004)):
        entry=[]
        eps=1e-5
        for sign,bound,offset,slope in ((-1,lo,-eps,0),(-1,lo,eps,1),(1,hi,-eps,-1),(1,hi,eps,0)):
            delta=torch.tensor(math.log(bound+offset),dtype=torch.float64,requires_grad=True)
            if method=="gspo":
                loss=sequence_term(delta,sign)
            else:
                old=delta.new_tensor([math.log(.8)])
                loss,_=token_loss(method, old+delta, old, old.new_tensor([sign]), old.new_ones(1), 1.)
            value,=torch.autograd.grad(loss,delta)
            assert abs(float(value)-slope*(bound+offset))<1e-8
            entry.append(float(value))
        results[method]=entry
    return results


def complete_update():
    source=read(HERE/"train-pools.json")["1"][:4]
    paths,legacy=[],[]
    rewards=[0.,.85,1.,0.]
    for i,(r,ret) in enumerate(zip(source,rewards)):
        ride=course.CourseRide(r)
        actual=[]
        old=[]
        for j in range(i+1):
            state=encode(ride.view())
            a=(i+j)%8
            lp=-2.08+j*.01
            actual.append((state,a,lp))
            old.append((state,a,ret if j==i else 0.,None,j==i,None,lp))
            if j<i:
                ride.step(a)
        paths.append(actual)
        legacy.append(old)
    a=initialize("scratch",SEED)
    b=initialize("scratch",SEED)
    a.learn_groups([legacy])
    fit(b,paths,advantages(rewards,"grpo","trial",{}),"grpo")
    assert a.updates==b.updates==2
    diff=max(float((x-y).detach().abs().max()) for x,y in zip(a.net.parameters(),b.net.parameters()))
    assert diff < 1e-7
    return diff


if __name__=="__main__":
    result=dict(boundary_gradients=gradients_at_bounds(),max_parameter_difference_G4=complete_update(),
                code=digest(HERE/"objectives.py"),gpu=torch.cuda.get_device_name())
    save(HERE/"numeric-audit.json",result)
    print(result,flush=True)
