"""Сверка loss и градиента с полным определением GRPO без обучения экспериментальных моделей."""
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch
import torch

import pooled_groups as method
from objectives import token_loss
from protocol import HERE, course, digest


def main():
    torch.manual_seed(103216)
    torch.set_num_threads(1)
    net=torch.nn.Linear(3,8).double()
    rng=random.Random(44)
    paths=[]
    adv=[]
    for i in range(64):
        length=rng.choice([1,2,3,7,16,19,37,96])
        a=[-1.10,.36,.95,-.2,0.,0.,0.,0.][i%8]
        adv.append(a)
        path=[]
        for j in range(length):
            obs=torch.randn(3,dtype=torch.float64)
            act=rng.randrange(8)
            old=float(net(obs).detach().log_softmax(0)[act])+rng.uniform(-.45,.45)
            path.append((obs,act,old))
        paths.append(path)
    def logps(learner,rows):
        states,actions,old=zip(*rows)
        cur=learner.net(torch.stack(states)).log_softmax(1)[range(len(rows)),list(actions)]
        return cur,cur.new_tensor(old)
    learner=SimpleNamespace(net=net,cfg={"batch":11},rng=random.Random(908),
                            optim=torch.optim.Adam(net.parameters(),lr=1e-4))
    expected=0.
    for p,a in zip(paths,adv):
        cur,old=logps(learner,p)
        loss,_=token_loss("grpo",cur,old,torch.full_like(cur,a),torch.ones_like(cur),1.)
        expected+=loss/len(paths)
    goal=torch.autograd.grad(expected,tuple(net.parameters()))
    def fixed_grads(learner):
        captures.append([p.grad.detach().clone() for p in learner.net.parameters()])
        return 0.
    captures=[]
    with patch.object(method,"logps",logps),patch.object(method,"update",fixed_grads):
        result=method.fit_pooled(learner,paths,adv,"grpo")
        n=len(paths)//4
        error=max(float((torch.stack([row[i] for row in captures]).mean(0)-t).abs().max()) for i,t in enumerate(goal))
        loss_error=abs(sum(r[0] for r in result)/len(result)-float(expected.detach()))
        assert len(captures)==len(result)==2*n and max(error,loss_error)<1e-12
        for count in (1,3,16):
            captured=method.partition(paths[:count*4],random.Random(618),count)
            expected_pairs={(i,j) for i,p in enumerate(paths[:count*4]) for j in range(len(p))}
            flattened=[pair for group in captured for pair in group]
            assert len(flattened)==len(expected_pairs) and set(flattened)==expected_pairs
        captures.clear()
        zeros=method.fit_pooled(learner,paths[:12],[0.]*12,"grpo")
        assert len(zeros)==len(captures)==6 and all(not p.count_nonzero() for item in captures for p in item)
    course.register(method.OUT/"check.json",dict(driver=digest(HERE/"pooled_groups.py"),check=digest(Path(__file__)),
        gradients_max_error=error,loss_error=loss_error,paths=len(paths),minibatches=len(result),flat_minibatches=len(zeros),
        weight_check="Mean of fixed-weight logical minibatch gradients recovers ordinary trajectory-weighted clipped GRPO; each unpadded command appears once per epoch."))
    print("loss error",loss_error,"max gradient error",error,"optimizer steps",len(result),flush=True)


if __name__=="__main__":
    main()
