"""Compare deployed E87 geometric masks and padded dense outputs on registered synthetic data."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
sys.path.insert(0,str(EXP))
from policy_impl import (BlindView, FieldNet, address_weights, encode, opening_fields,
                         pad, physical_batch)
from graphs import DIR


def check_graphs():
    expected=json.loads((HERE/"V87-GRAPH.json").read_bytes())
    all_cases=expected["cases"]+[expected["ABF"],expected["AB_dotF"]]
    errors=[]
    for i,c in enumerate(all_cases):
        g=c["grid"]
        h,w=len(g),len(g[0])
        x,y=c["position"]
        X,Y=c["B"]
        board=np.frombuffer("".join(g).encode(),dtype=np.uint8).reshape(h,w)
        legal=np.array([0<=x+dx<w and 0<=y+dy<h and "#" not in
                        (g[y+dy][x+dx],g[y+dy][x],g[y][x+dx]) for dx,dy in DIR])
        masks=opening_fields(board,y*w+x,Y*w+X,legal,False)
        actual=sum(masks[a].astype("int16")*(1<<a) for a in range(8)).ravel().tolist()
        if actual!=c["action_bits"]:
            errors.append(dict(case=i,expected=c["action_bits"],actual=actual))
    return dict(graphs=len(all_cases),destinations=expected["totals"]["destinations"],errors=errors)


def synth(grid):
    h,w=len(grid),len(grid[0])
    x,y=next((x,y) for y,row in enumerate(grid) for x,v in enumerate(row) if v=="A")
    X,Y=next((x,y) for y,row in enumerate(grid) for x,v in enumerate(row) if v=="B")
    physical=[r.replace("A",".") for r in grid]
    mem=[[s if s in "FR" else "?" for s in row] for row in physical]
    window=[]
    for j in range(y-1,y+2):
        line=[]
        for i in range(x-1,x+2):
            c="#"
            if 0<=i<w and 0<=j<h:
                mem[j][i]=c=physical[j][i]
            line.append(c)
        window.append("".join(line))
    # Both F in the open rectangle and R in the rotated one are immediate legal neighbors.
    f=2 if grid==["ABF"] else 1 if any("F" in r for r in grid) else None
    r=1 if any("R" in line for line in grid) else None
    view=BlindView(tuple("".join(line) for line in mem),tuple(window),(x,y),X-x,Y-y,f,r,None,None)
    a,l=encode(view)
    return a,l,address_weights(view)


def batch_logits(net,items):
    x,legal,_=zip(*items)
    valid=pad([np.ones(a.shape[1:],bool) for a in x],"cpu")
    return net(pad(x,"cpu"),valid,torch.as_tensor(np.stack(legal)))


def main():
    graph=check_graphs()
    torch.set_num_threads(1)
    torch.manual_seed(87087)
    small=[synth(g) for g in (["A..",".FB"],["A.",".R",".B"],["ABF"])]
    isolated=synth(["A#B"])
    distractor=(np.ones((20,11,15),np.float32),np.ones(8,bool),np.full((11,15),1/165,np.float32))
    net=FieldNet().eval()
    records=[]
    with torch.inference_mode():
        for variant in ("initial","nonzero"):
            if variant=="nonzero":
                net.output.weight.normal_(0,.25)
                net.output.bias.normal_(0,.1)
            for i,item in enumerate(small):
                _,h,w=item[0].shape
                logits=batch_logits(net,[item])[0]
                prob=physical_batch(net,[item],"cpu")[0]
                for extra in (small[(i+1)%3],distractor):
                    inputs=[extra,item]
                    padded=batch_logits(net,inputs)[1,:,:h,:w]
                    mixed=physical_batch(net,inputs,"cpu")[1]
                    records.append(dict(variant=variant,shape=[h,w],other_shape=extra[0].shape[-2:],
                         max_logit_delta=float((logits-padded).abs().max()),max_prob_delta=float((prob-mixed).abs().max()),
                         same_argmax=int(prob.argmax())==int(mixed.argmax()),
                         legal_support=np.array_equal((prob.numpy()>0),item[1]) and np.array_equal((mixed.numpy()>0),item[1])))
        zero=physical_batch(net,[isolated],"cpu")[0].tolist()
    result=dict(source_sha=sha256((EXP/"policy_impl.py").read_bytes()).hexdigest(),graph=graph,padding=records,
                isolated_legal=isolated[1].tolist(),isolated_policy=zero,torch=torch.__version__)
    with (HERE/"V87-PAD-GRAPH.json").open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2)
    assert not graph["errors"] and all(r["same_argmax"] and r["legal_support"] and
           max(r["max_logit_delta"],r["max_prob_delta"])<=1e-5 for r in records)


if __name__=="__main__":
    main()
