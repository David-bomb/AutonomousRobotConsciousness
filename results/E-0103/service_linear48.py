"""Сокращение почти линейных вкладов скрытого слоя по публичным наблюдениям train."""
from pathlib import Path
import torch
from protocol import HERE,digest,course,read
from service_start48_training import load as first
from service_postcredit48_v2 import data_of,BANK,SOURCE
from service_start48 import OUT as START
from service_leaf_training import policy
from service_head_training import UNITS
from frontier_data import FOLDER

OUT=HERE/"linear48"
OFFSET=4.
LIMIT=.85
CUT=12

def inputs(device):
    g=first()
    parts=[g["head"]]
    for n in (0,1):
        z,_,_=data_of(n)
        assert torch.allclose(z["head"][z["step"]==0],g["head"][n::4],atol=2.e-5)
        parts.append(z["head"][z["step"]>0])
    x=torch.cat(parts).to(device)
    assert x.shape==(88226,627) and (x[:3840,623]==1).all() and (x[3840:,623]==0).all()
    return x

def propose(net,x):
    h=net.head[0](x)
    w=net.head[2].weight.T
    q=net.head(x)
    a=q.argmax(1)
    count=(h>0).sum(0).tolist()
    order=sorted([u for u in range(len(h[0])) if count[u]>=LIMIT*len(x) and u not in UNITS],key=lambda u:(-count[u],u))
    assert len(order)>=16
    keep=[]
    steps=[]
    current=q
    for u in order:
        if len(keep)==CUT:break
        diff=h[:,u].clamp(max=0)[:,None]*w[None,u]
        estimate=current+diff
        changed=int((estimate.argmax(1)!=a).sum())
        steps.append(dict(unit=u,positive=count[u],changed=changed))
        if not changed:
            keep.append(u)
            current=estimate
    assert len(keep)==CUT
    more=[u for u in order if u not in keep][:16-CUT]
    return dict(small=keep,large=keep+more,top=order[:16]),steps

@torch.no_grad()
def collapse(net,selected):
    take=list(selected)
    assert len(take)==len(set(take)) and not set(take)&set(UNITS)
    assert len(take)in (12,16)
    keep=take[:8]
    spare=take[8:]
    first,final=net.head[0],net.head[2]
    dtype=first.weight.dtype
    outgoing=final.weight[:,take].double()
    a=outgoing@first.weight[take].double()
    b=outgoing@first.bias[take].double()+OFFSET
    first.weight[keep]=a.to(dtype=dtype)
    first.bias[keep]=b.to(dtype=dtype)
    first.weight[spare]=0.
    first.bias[spare]=0.
    final.weight[:,take]=0.
    final.weight[:,keep]=torch.eye(8,device=a.device,dtype=dtype)
    final.bias-=OFFSET
    return spare

def details(ref,net,x,take):
    h=ref.head[0](x)[:,take]
    w=ref.head[2].weight[:,take]
    q=ref.head(x)
    d=h.clamp(max=0)@w.T
    expected=q+d
    estimated=net.head(x)
    low=float(net.head[0](x)[:,take[:8]].min())
    assert low>0 and torch.allclose(expected,estimated,atol=2.e-5,rtol=0.)
    assert not net.head[0](x)[:,take[8:]].any()
    assert not net.head[2].weight[:,take[8:]].any()
    mask=estimated.argmax(1)!=q.argmax(1)
    return dict(low=low,n=len(x),mismatch=int(mask.sum()),initial=int(mask[:3840].sum()),later=int(mask[3840:45821].sum()),
        rotated_later=int(mask[45821:].sum()),negative=int((h<0).any(1).sum()),maximum=float((q-estimated).abs().max()),
        residual=float((estimated-expected).abs().max()),rms=float((q-estimated).square().mean().sqrt()))

def verified():
    rec=read(OUT/"result.json")
    assert rec["registration"]==digest(OUT/"registration.json")and rec["choice"]==digest(OUT/"selection.json")
    assert read(OUT/"registration.json")["source"]==digest(SOURCE/"weights.pt")
    assert read(OUT/"registration.json")["driver"]==digest(Path(__file__))
    return read(OUT/"selection.json")["options"]

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    x=inputs("cpu")
    ref=policy(SOURCE/"weights.pt","cpu")
    options,steps=propose(ref,x)
    checks={}
    for name,take in options.items():
        net=policy(SOURCE/"weights.pt","cpu")
        spare=collapse(net,take)
        checks[name]=details(ref,net,x,take)
        checks[name]["spare"]=spare
    print(options,checks,flush=True)
    course.register(OUT/"registration.json",dict(driver=digest(Path(__file__)),source=digest(SOURCE/"weights.pt"),train=digest(FOLDER/"train.json"),
        bank=[digest(BANK/str(i)/"result.json")for i in (0,1)],first=digest(START/"result.json"),offset=OFFSET,cutoff=LIMIT,cut=CUT,
        design="Frozen CPU diagnostic only. On 3840 native and rotated starts and all later inputs of unrotated and 90 degree training trajectories, identify frequent positive activations. Bypass the rectifier algebraically for up to twelve units if the running approximation keeps every greedy action. Also check those twelve plus four highest remaining frequencies and the sixteen most positive. Replace their contributions by eight affine outputs shifted above zero. Check the folded ReLUs, score errors and actual decisions. Not an identity for arbitrary unseen inputs. No evaluation data or use of private resources."))
    course.register(OUT/"selection.json",dict(options=options,steps=steps))
    course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),choice=digest(OUT/"selection.json"),checks=checks))
    assert verified()==options
if __name__=="__main__":main()
