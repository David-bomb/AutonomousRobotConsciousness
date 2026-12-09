import copy
from dataclasses import fields
import numpy as np
import torch
from common import HERE, SEED, digest, event, save
from runtime import Ride, Navigator, bank, encode, tensors, train_pool, penalty

def smoke():
    torch.manual_seed(SEED)
    sample=dict(name="synthetic",family="qa",grid=["A.BF","...R"],fuel=100,health=100)
    snap=Ride(sample).view()
    twin=Ride(dict(sample,fuel=1,health=2)).view()
    assert snap==twin and len(fields(snap))==9
    state=encode(snap)
    assert all(np.array_equal(a,b) for a,b in zip(state,encode(twin)))
    assert state[0][0,2]==1  # Unseen cell inside the field.
    inputs=tensors([state,state])
    assert inputs[0][0,0,4].item()==0 and inputs[0][0,0,2].item()==1
    net=Navigator().cuda()
    target=copy.deepcopy(net)
    opt=torch.optim.Adam(net.parameters(),lr=.0003)
    output=net(*inputs)
    altered=inputs[0].clone()
    altered[:,:,4:]=2
    altered[:,2:,:]=5
    assert torch.equal(output,net(altered,*inputs[1:]))
    with torch.no_grad():
        expected=target(*inputs).amax(1)
    loss=torch.nn.functional.smooth_l1_loss(output[:,0],expected+1.)
    assert loss.is_cuda and all(p.is_cuda for n in (net,target) for p in n.parameters())
    loss.backward()
    assert all(p.grad is not None and p.grad.is_cuda for p in net.parameters())
    orig=net.head[-1].weight.detach().clone()
    opt.step()
    assert not torch.equal(orig,net.head[-1].weight)
    outcomes={}
    for kind in ("EMPTY","BROKEN","LIMIT","SUCCESS"):
        row=dict(sample,fuel=1 if kind=="EMPTY" else 100, health=1 if kind=="BROKEN" else 100)
        ride=Ride(row)
        if kind=="LIMIT":
            ride.env.limit=2
        rewards=[]
        done=False
        while not done:
            reward,done=ride.step(1 if kind=="SUCCESS" else 0)
            rewards.append(reward)
        assert ride.env.status.name==kind and not any(rewards[:-1])
        assert rewards[-1]==(1-.01*(2/6)**.5 if kind=="SUCCESS" else 0)
        outcomes[kind]=rewards
    for t,expected in [(50,.01),(150,.02),(250,.035),(5000,.15)]:
        assert abs(penalty(t,50,"base")-expected)<1e-8
    train=bank("train")
    val=bank("stage")
    assert train_pool(train[:1])==train[:1]
    try:
        train_pool([val[0]])
    except ValueError:
        pass
    else:
        raise AssertionError("stage row accepted for training")
    output=HERE/"qa.json"
    save(output,dict(seed=SEED,pytorch=str(torch.__version__),cuda=torch.version.cuda,
                     gpu=torch.cuda.get_device_name(),device=str(loss.device),
                     parameters=sum(p.numel() for p in net.parameters()),hidden_invariance=True,
                     padding_invariance=True,training_whitelist=True,rewards=outcomes,
                     code=digest(HERE/"qa.py"),runtime=digest(HERE/"runtime.py")))
    event("C95-QA","Проверка CUDA и симулятора","Допуск пройден. 93 152 параметра, партия, потеря и градиенты на cuda:0. Три вида поражения дали 0. Скрытые запасы и заполнитель холста не меняют выход.",output)

if __name__=="__main__":
    smoke()
