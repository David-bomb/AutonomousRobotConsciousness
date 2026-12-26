"""Confirm censoring, absence of masked sensor channels, normalized legal mask scores and action marginals."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
BR=HERE.parent
sys.path.insert(0,str(BR))
from sensor_policy import MaskNet, encode, geometry, BlindView
def main():
    torch.set_num_threads(1)
    # A fully known line. F is 512 steps east, the western dead end has no route after removing the centre.
    width=515
    known=list("."*width)
    known[0]="B"
    known[513]="F"
    v=BlindView(("".join(known),),("###","B..","###"),(1,0),-1,0,512,None,None,None)
    raw=torch.from_numpy(geometry(v)[:1])
    assert raw[0,3,2]==raw[0,1,2]==512
    kind=torch.tensor([0])
    x,p=encode(raw,torch.tensor([[512.,-1.]]),kind,"FR")
    assert not x[0,3,-1] and p[0,3]==0
    inputs={}
    for reveal in ("FR","F","R",""):
        base,prior=encode(raw,torch.tensor([[7.,13.]]),kind,reveal)
        for k,letter in enumerate("FR"):
            if letter in reveal:
                continue
            for alt in (-1.,0.,42.,512.):
                ds=torch.tensor([[7.,13.]])
                ds[0,k]=alt
                y,q=encode(raw,ds,kind,reveal)
                assert torch.equal(y,base) and torch.equal(q,prior)
        inputs[reveal]=(base,prior)
    inp,prior=inputs["FR"]
    torch.manual_seed(8001)
    net=MaskNet().eval()
    with torch.no_grad():
        net.pair.bias.copy_(torch.linspace(-2,2,28))
        h=net.body(inp.flatten(1))
        unary=(net.unary(h)+prior).numpy()[0]
        pair=net.pair(h).numpy()[0]
        pairs=[(i,j) for i in range(8) for j in range(i+1,8)]
        max_error=0.
        for legal in (1,9,38,255):
            pred=net(inp,prior,torch.tensor([legal]),"joint").softmax(-1)[0].numpy()
            enumerated=np.zeros(255)
            ids=[s for s in range(1,256) if s&legal==s]
            energies=[]
            for s in ids:
                u=sum(float(unary[i]) for i in range(8) if s&(1<<i))
                j=sum(float(c) for c,(i,k) in zip(pair,pairs) if s&(1<<i) and s&(1<<k))
                energies.append(u+j)
            weights=np.exp(np.array(energies)-max(energies))
            enumerated[np.array(ids)-1]=weights/weights.sum()
            err=float(np.max(abs(pred-enumerated)))
            assert err<1e-6 and np.all(pred[enumerated==0]==0)
            marg=pred@net.bits.numpy()
            target=[sum(enumerated[s-1] for s in ids if s&(1<<i)) for i in range(8)]
            assert np.allclose(marg,target,atol=1e-6)
            max_error=max(max_error,err)
    result=dict(width=width,actual_d=512,western_dead_end_false_certificate_removed=True,
                disabled_channel_perturbations=16,legal_masks_examined=[1,9,38,255],
                max_probability_error=max_error,source_sha256=sha256((BR/"sensor_policy.py").read_bytes()).hexdigest())
    with (HERE/"encoding-audit.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    main()
