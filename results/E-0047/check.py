"""J-GATE: behavior of the waypoint decoder and the residual at initialization."""
import numpy as np
import torch
from common import BlindView,HERE,RUNS,initial,sha,write
from policy_impl import CENTER,Encoder,MOVES,MODES,SIZE,features,waypoint_vote


def main():
    out=RUNS/"J-GATE";out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(47002);torch.set_num_threads(1);net=initial()
    view=BlindView(("....",".#..","...B"),("###","#..","#.#"),(0,0),3,2,None,None,None,None)
    other=BlindView(("..F.",".#..","...B"),("###","..F",".#."),(1,0),2,2,1,None,MOVES[1],True)
    local,g,_,legal=features(view)
    assert legal.tolist()==[False,True,True,False,False,False,False,False]
    assert local[0,0]==0 and not g[:,1,1].any()
    point=np.zeros(SIZE*SIZE);point[CENTER]=1.
    votes,mass=waypoint_vote(local,legal,point,True)
    assert mass==0 and not votes.any()
    point[CENTER]=0.;point[CENTER+1]=1.
    votes,mass=waypoint_vote(local,legal,point,True)
    assert mass==1. and votes.argmax()==1 and votes[1]==1.
    tests=[]
    for mode in MODES:
        enc=Encoder(net,mode,0.)
        a=enc.encode(view)
        enc.encode(other)
        fresh=Encoder(net,mode,0.).encode(view)
        assert all(np.array_equal(z,k) for z,k in zip(a,fresh))
        ctx,prior,valid=a
        assert not ctx[16:24].any()
        with torch.no_grad():logits=net(*(torch.from_numpy(x) for x in a))
        assert np.array_equal(logits.numpy()[valid],prior[valid])
        assert int(logits.argmax())==int(np.where(valid,prior,-1e4).argmax())
        tests.append(dict(mode=mode,action=int(logits.argmax())))
    write(out/"result.json",dict(zero_mass=True,single_neighbor=True,no_guard=True,checks=tests,code=sha(HERE/"check.py")))


if __name__=="__main__":
    main()
