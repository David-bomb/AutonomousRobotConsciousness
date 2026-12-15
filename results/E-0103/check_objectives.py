"""Малые численные проверки до запуска матрицы."""
import math
import torch

from protocol import HERE, SEED, course, digest, read, save
from measure import initialize
from objectives import accepted, advantages, fit_sequences, logps, sequence_term, token_loss
from runtime import encode


def check():
    old = torch.tensor([.1,.2,.3,.4]).log()
    base = torch.tensor([.6,.95,1.1,1.5]).log()
    a = torch.tensor([-1.,1.,0.,1.])
    w = torch.tensor([.5,1.5,1.5,.5])
    facts = {}
    for method in ("grpo","llds","sapo","dcpo","dapo"):
        delta = base.clone().requires_grad_()
        loss, _ = token_loss(method, old + delta, old, a, w, 4/3)
        grad, = torch.autograd.grad(loss,delta)
        def scalar(x):
            terms = []
            for i, d in enumerate(x):
                av = float(a[i])
                ratio = math.exp(d)
                lo, hi = .8, (1.28 if method == "dapo" else 1.2)
                if method == "dcpo":
                    q = math.exp(float(old[i]))
                    lo = .5+.5*math.sqrt(max(0,1-.64/q))
                    hi = min(10,.5+.5*math.sqrt(1+.8/q))
                    if av < 0:
                        ratio = min(10, ratio)
                term = min(ratio*av,max(lo,min(hi,ratio))*av)
                if method == "sapo" and av>0 and d<0:
                    term += .1*d
                value = -term*float(w[i])
                if method == "llds" and av>=0:
                    value += .2*(4/3)*max(-d,0)
                terms.append(value)
            return sum(terms)/len(terms)
        x = base.tolist()
        assert abs(float(loss.detach())-scalar(x)) < 1e-6
        for i in range(len(x)):
            plus, minus = x[:], x[:]
            plus[i] += 1e-4
            minus[i] -= 1e-4
            assert abs(float(grad[i])-(scalar(plus)-scalar(minus))/2e-4)<2e-5
        facts[method] = dict(loss=float(loss.detach()), gradient=grad.tolist())
    history = {}
    first = advantages([0.,1.,0.,1.],"dcpo","a",history)
    assert first[0]<0<first[1]
    assert all(v>0 for v in advantages([1.,1.,1.,1.],"dcpo","a",history))
    assert advantages([1.]*4,"dcpo","b",history)==[0.]*4
    assert not accepted("dapo",[{"success":1}]*4) and not accepted("dapo",[{"success":0}]*4)
    assert accepted("dapo",[{"success":1},{"success":0}])
    learner = initialize("scratch",SEED)
    task = read(HERE/"train-pools.json")["1"][0]
    state = encode(course.CourseRide(task).view())
    rewards = [0.,1.,0.,.9]
    adv = advantages(rewards,"grpo","a",{})
    paths = [[(state, j, -2.05) for _ in range(j+1)] for j in range(4)]
    part = [(*r,a,10/(4*len(p))) for p,a in zip(paths,adv) for r in p]
    cur, old_cuda = logps(learner, part)
    a_cuda,w_cuda = cur.new_tensor([r[3:] for r in part]).T
    actual,_ = token_loss("grpo",cur,old_cuda,a_cuda,w_cuda,1.)
    legacy = learner.actor_loss(part)
    params = list(learner.net.parameters())
    grad = torch.autograd.grad(actual,params)
    ref = torch.autograd.grad(legacy,params)
    assert torch.allclose(actual,legacy) and all(torch.allclose(g,r,atol=1e-6) for g,r in zip(grad,ref))
    # Compare complete-trajectory gradients against the exact two-pass expression.
    cur, old_cuda = logps(learner,paths[3])
    old_cuda = cur.detach() + cur.new_tensor([.002,-.004,.003,-.001])
    delta = (cur-old_cuda).mean()
    full_loss = sequence_term(delta, -1.)
    full_grad = torch.autograd.grad(full_loss,params)
    mean = delta.detach().requires_grad_()
    coeff, = torch.autograd.grad(sequence_term(mean,-1.),mean)
    assert float(coeff) > .99
    learner.optim.zero_grad(set_to_none=True)
    for sub in (paths[3][:1],paths[3][1:]):
        log,_ = logps(learner,sub)
        (log.sum()*coeff/len(paths[3])).backward()
    assert all(torch.allclose(p.grad,g,rtol=1e-4,atol=1e-5) for p,g in zip(params,full_grad))
    before = [p.detach().clone() for p in params]
    fit_sequences(learner,paths,adv)
    assert all(p.is_cuda for p in params) and any(not torch.equal(p,b) for p,b in zip(params,before))
    facts.update(gspo=dict(loss=float(full_loss.detach()),coefficient=float(coeff)),
                 cuda_update=str(params[0].device),gpu=torch.cuda.get_device_name(),legacy_equal=True,
                 dcpo_revisit=True,dapo_filter=True,method_code=digest(HERE/"objectives.py"))
    save(HERE/"objective-check.json",facts)
    print(facts,flush=True)


if __name__=="__main__":
    check()
