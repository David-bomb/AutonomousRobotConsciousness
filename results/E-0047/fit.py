"""Fit the immediate action and eight-step waypoint heads under equal map sampling."""
import argparse
import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F
from common import HERE,ROUTES,PINS,RUNS,append,initial,records,sha,write
from policy_impl import CENTER,RADIUS,SIZE,waypoint_vote

KEYS=("local","overview","scalar","legal","action","point")


def load(roles):
    root=RUNS/"J01";index=root/"index.jsonl"
    accepted=json.loads((root/"ready.json").read_text(encoding="utf-8"))
    if sha(index)!=accepted["index"]:raise ValueError("data index changed")
    rows=[];offset=[0];parts={k:[] for k in KEYS}
    for r in records(index):
        if r["role"] not in roles:continue
        xp,yp=root/r["observed"],root/r["targets"]
        if (sha(xp),sha(yp))!=(r["xsha"],r["ysha"]):raise ValueError(r["name"])
        with np.load(xp) as x,np.load(yp) as y:
            for k in KEYS:parts[k].append((x if k in x else y)[k])
        rows.append(r);offset.append(offset[-1]+r["samples"])
    arrays={k:np.concatenate(v) for k,v in parts.items()}
    return rows,np.asarray(offset),arrays


def objective(model,data,idx):
    inputs=[torch.as_tensor(data[k][idx],device="cuda") for k in KEYS[:4]]
    target=[torch.as_tensor(data[k][idx],device="cuda",dtype=torch.long) for k in KEYS[4:]]
    out=model(*inputs)
    losses=[F.cross_entropy(z,y) for z,y in zip(out,target)]
    return sum(losses),out,losses


def optimize(tag,out):
    rows,offset,data=load({"fit","tune"})
    fit=np.array([i for i,r in enumerate(rows) if r["role"]=="fit"])
    tune=[]
    for i,r in enumerate(rows):
        if r["role"]=="tune":
            raw=hashlib.sha256(("47002/tune/"+r["name"]).encode()).digest()[:8]
            tune.append(offset[i]+int.from_bytes(raw,"big")%r["samples"])
    if (len(fit),len(tune))!=(7200,400):raise ValueError("unexpected split")
    torch.manual_seed(47002);rng=np.random.default_rng(47002)
    model=initial().spatial.cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001)
    ready=json.loads((RUNS/"J01/ready.json").read_text(encoding="utf-8"))
    write(out/"inputs.json",dict(code=sha(HERE/"fit.py"),model=sha(HERE/"policy_impl.py"),index=ready["index"],
          tune_positions=list(map(int,tune)),seed=47002,gpu=torch.cuda.get_device_name(),device="cuda"))
    best=float("inf");start=1
    if tag=="J02t":
        chk=torch.load(RUNS/"J02p/resume.pt",map_location="cuda",weights_only=True)
        opt.load_state_dict(chk["opt"]);model.load_state_dict(chk["net"]);rng.bit_generator.state=chk["rng"];start=2
    for u in range(start,2 if tag=="J02p" else 6001):
        ids=rng.choice(fit,96)
        ix=rng.integers(offset[ids],offset[ids+1]);opt.zero_grad()
        loss,logits,losses=objective(model,data,ix)
        if not bool(torch.isfinite(loss)):raise ValueError("nonfinite cross entropy")
        if tag=="J02p":
            before=[p.detach().clone() for p in model.parameters()]
            old=[z.detach().softmax(-1) for z in logits]
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.));opt.step()
        if tag=="J02p":
            with torch.no_grad():
                after=objective(model,data,ix)[1]
                shifts=[float((z.softmax(-1)-orig).abs().max()) for z,orig in zip(after,old)]
                dw=max(float((p-q).abs().max()) for p,q in zip(model.parameters(),before))
            write(out/"pilot.json",dict(weights=dw,physical_head=shifts[0],waypoint_head=shifts[1],
                  gradient=grad,losses=[float(v.detach()) for v in losses],peak=torch.cuda.max_memory_reserved()))
            if not np.isfinite(grad) or min(dw,grad,*shifts)<=0:raise ValueError("invalid pilot")
            torch.save(dict(net=model.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state),out/"resume.pt")
        elif u%100==0:
            record=dict(update=u,train=float(loss.detach()),gradient=grad,peak=torch.cuda.max_memory_reserved())
            if u%2000==0:
                total=0.
                with torch.no_grad():
                    for j in range(0,len(tune),80):
                        batch=tune[j:j+80]
                        total+=float(objective(model,data,batch)[0])*len(batch)
                record["tune"]=total/len(tune)
                if record["tune"]<best:
                    best=record["tune"];torch.save(model.state_dict(),out/"frozen.pt");write(out/"selection.json",record)
            append(out/"updates.jsonl",record)


def held(out):
    rows,offset,arrays=load({"held"})
    if len(rows)!=400 or sha(ROUTES)!=PINS[ROUTES]:raise ValueError("unexpected diagnostic inputs")
    paths={r["name"]:r["path"] for r in records(ROUTES)}
    torch.manual_seed(47002)
    first=initial().spatial.cuda()
    trained=initial().spatial.cuda()
    weights=RUNS/"J02t/frozen.pt"
    trained.load_state_dict(torch.load(weights,map_location="cuda",weights_only=True))
    permap=[]
    with torch.no_grad():
        for i,r in enumerate(rows):
            ids=np.arange(offset[i],offset[i+1]);target=arrays["point"][ids]
            def distance(a,b):
                return np.maximum(np.abs(a%SIZE-b%SIZE),np.abs(a//SIZE-b//SIZE))
            result={"center_error":float(distance(target,CENTER).mean())}
            pointprobs=None
            for name,model in (("initial",first),("learned",trained)):
                direct,point=objective(model,arrays,ids)[1]
                result[name+"_direct_accuracy"]=float((direct.argmax(-1).cpu().numpy()==arrays["action"][ids]).mean())
                result[name+"_point_error"]=float(distance(point.argmax(-1).cpu().numpy(),target).mean())
                if name=="learned":pointprobs=point.softmax(-1).cpu().numpy()
            diagnostics=[];track=paths[r["name"]]
            with np.load(RUNS/"J01"/r["observed"]) as obs:
                memories=obs["memory"]
            for j,index in enumerate(ids):
                y=int(target[j]);one=np.zeros(SIZE*SIZE);one[y]=1.
                local=arrays["local"][index];legal=arrays["legal"][index]
                votes,mass=waypoint_vote(local,legal,one,True)
                predicted,pred_mass=waypoint_vote(local,legal,pointprobs[j],True)
                stop=min(4*j+RADIUS,len(track)-1)
                service=any(memories[j,cy,cx] in (4,5) for cx,cy in track[4*j+1:stop+1])
                diagnostics.append(dict(consistent=bool(votes[arrays["action"][index]]>0),ties=int((votes>0).sum()),
                         oracle_mass=mass,predicted_mass=pred_mass,predicted_matches=bool(predicted.argmax()==arrays["action"][index]),
                         service=bool(service),short_suffix=len(track)-1-4*j<RADIUS))
            permap.append(result)
            append(out/"maps.jsonl",dict(name=r["name"],samples=len(ids),metrics=result,decoder=diagnostics))
    write(out/"result.json",dict(maps=len(rows),weights=sha(weights),metrics={k:float(np.mean([r[k] for r in permap])) for k in permap[0]}))


def main():
    parser=argparse.ArgumentParser();parser.add_argument("tag",choices=("J02p","J02t","J02h"))
    tag=parser.parse_args().tag
    out=RUNS/tag;out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.29)
    if tag=="J02h":held(out)
    else:optimize(tag,out)


if __name__=="__main__":
    main()
