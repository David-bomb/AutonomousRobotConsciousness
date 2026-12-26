"""Contract and ordering checks for Q-CHECK, on synthetic fields and five T00 maps."""
import json
from types import SimpleNamespace
import numpy as np
import torch
from common import BlindView, HERE, RUNS, TRAIN, Z, bank, environment, initial, sha, write
from policy_impl import Encoder, Field, previous, supported_action


def examples():
    f=Field.__new__(Field)
    f.snapshot=SimpleNamespace(front=[0,1],targets=[3],dist=np.array([[0,1],[0,2],[9,0]],float))
    f.cost=np.array([[[1,1,1,9,9]],[[4,4,4,4,4]]],float)
    prices,each=f.action_cost(0,np.array([0,1]),np.array([.25,0,.25,0,.5]))
    assert np.allclose(prices,[2.5,0]) and np.allclose(each[1],0)
    f.snapshot.front=[]
    f.snapshot.dist=np.array([[3,0]],float)
    assert np.allclose(f.all_lengths(0),3) and np.allclose(f.all_lengths(1),0)
    f.snapshot=SimpleNamespace(front=[],targets=[0,1,2],kinds=np.array([0,1,1]),
                               dist=np.array([[6],[2],[5]],float))
    weights,pred=f.posterior(0,(2,None),True)
    assert np.allclose(pred[1:].min(0),2) and np.allclose(weights,.2)
    f.snapshot.dist[1:]=previous.INF
    assert f.posterior(0,(0,None),True)[0] is None
    assert np.allclose(f.posterior(0,(None,None),True)[0],.2)
    f.all_lengths=lambda p:np.array([[2,3,4,5,6],[0,1,2,3,4],[5,4,3,2,1]],float)
    w,_=f.posterior(0,(0,None),True)
    expected=np.exp(-np.array([0,1,2,2,1],float));expected/=expected.sum()
    assert np.allclose(w,expected)
    ranked=np.array([[5,5,5,5,7],[4,4,4,4,8],[6,6,6,6,6]],float)
    weights=np.full(5,.2)
    assert supported_action(1,np.array([0,1]),ranked@weights,ranked,weights)==(0,.8)
    ranked[:,3]=ranked[:,4]
    assert supported_action(1,np.array([0,1]),ranked@weights,ranked,weights) is None
    return dict(mean_after_min=prices.tolist(),min_after_mean=4.,zero_measurement=w.tolist(),accepted_support=.8,rejected_support=.6)


def main():
    out=RUNS/"Q-CHECK";out.mkdir(parents=True,exist_ok=False)
    info=examples()
    split=json.loads((Z/"split.json").read_text(encoding="utf-8"))
    held=set(split["held"]);maps={r["name"]:r for r in bank(TRAIN)}
    torch.manual_seed(46003);net=initial()
    net.quantiles.load_state_dict(torch.load(RUNS/"Q01t/frozen.pt",weights_only=True,map_location="cpu"))
    board=np.full((7,11),2,np.uint8)
    board[1:6,1:4]=3;board[2,1]=1;board[1:6,7:10]=3
    board[3,8]=4;board[4,8]=6
    separated=Field(board,net.quantiles)
    assert len(separated.snapshot.front)>0
    assert separated.posterior(3*11+2,(4,None),True)[0] is None
    used=Encoder(net)
    checks=[]
    for i,name in enumerate(split["cases"]):
        if name not in held:continue
        path=Z/f"case-{i:04}.npz"
        with np.load(path) as a:
            board=a["boards"][0];x,y=map(int,a["real"][0]);p=y*board.shape[1]+x
            readings=a["readings"].copy()
        mask=np.ones(board.shape,bool);mask[y,x]=False
        changed=readings.copy();changed[:,mask]=23
        field=Field(board,net.quantiles)
        def result(grid):
            scalars=tuple(int(r) if r>=0 else None for r in grid[:,y,x])
            w,dist=field.posterior(p,scalars,True)
            avg,ranked=field.action_cost(0,np.array([p]),w) if w is not None else ([],[])
            return w,dist,avg,ranked
        a,b=result(readings),result(changed)
        assert all(np.array_equal(left,right) for left,right in zip(a,b))
        view=BlindView.observe(environment(maps[name]).view)
        one=Encoder(net)
        va=used.encode(view);vb=one.encode(view)
        assert all(np.array_equal(k,j) for k,j in zip(va,vb))
        with torch.no_grad():
            action=int(net(*(torch.from_numpy(v) for v in va)).argmax())
        checks.append(dict(name=name,source=sha(path),x=x,y=y,other_cells=int(mask.sum()),action=action))
        if len(checks)==5:break
    assert len(checks)==5
    write(out/"result.json",dict(examples=info,cases=checks,code=sha(HERE/"check.py")))


if __name__=="__main__":
    main()
