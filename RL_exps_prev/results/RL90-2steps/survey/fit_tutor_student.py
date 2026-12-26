"""Adapt ordinary observation features to navigator actions and paired episode quality."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from tutor_student import HERE,Student
from directional import rotate,action_map


def dataset():
    packs=[[],[]]
    folder=HERE/"tutor-demonstrations"
    for i in range(400):
        result=json.loads((folder/f"{i:05}.json").read_bytes())["runs"]
        baseline=result["first"]["outcome"]=="SUCCESS"
        seen=set()
        with np.load(folder/f"{i:05}.npz") as z:
            for mode in ("first-service","early","urgent","first"):
                teacher_wins=result[mode]["outcome"]=="SUCCESS"
                delta=int(teacher_wins)-int(baseline)
                for x,mask,a,own in zip(*(z[mode+"_"+k] for k in ("image","mask","action","own"))):
                    key=(x.tobytes(),int(a),int(own),delta)
                    if key in seen:continue
                    seen.add(key)
                    # A full-trip difference is a weak group label for the quality head.
                    target=own if delta<0 else a if teacher_wins else own
                    weight=2.5 if delta else .30
                    packs[int(i%7==0)].append((x,mask,a,own,target,weight))
    return [tuple(np.stack(field) for field in zip(*rows)) for rows in packs]


def train():
    torch.manual_seed(29113031);rng=np.random.default_rng(29113031)
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    train,valid=dataset()
    model=Student().to(device)
    origin=torch.load(HERE/"opening.pt",weights_only=True,map_location=device)
    model.body.load_state_dict({k[5:]:v for k,v in origin.items() if k.startswith("body.")})
    opt=torch.optim.AdamW(model.parameters(),lr=.00024,weight_decay=.018)
    def at(data,k,ix):return torch.from_numpy(data[k][ix]).to(device)
    different=np.flatnonzero(train[2]!=train[3])
    decisive=np.flatnonzero((train[5]>1)&(train[2]!=train[3]))
    metrics=[];best=-1.
    for step in range(1,1101):
        ix=np.r_[rng.integers(len(train[0]),size=56),rng.choice(different,32),rng.choice(decisive,24)]
        t=int(rng.integers(8))
        z=model(rotate(at(train,0,ix),t))[:,action_map(t)]
        z=z.masked_fill(~at(train,1,ix)[:,:,None],-1e4)
        one=F.cross_entropy(z[:,:,0],at(train,2,ix).long())
        two=F.cross_entropy(z[:,:,1],at(train,4,ix).long(),reduction="none")
        w=at(train,5,ix).float()
        loss=one+(two*w).sum()/w.sum()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.0);opt.step()
        if step%100:continue
        with torch.no_grad():
            outputs=[]
            for left in range(0,len(valid[0]),96):
                idx=slice(left,left+96)
                pred=model(at(valid,0,idx)).masked_fill(~at(valid,1,idx)[:,:,None],-1e4)
                outputs.append(pred.argmax(dim=1).cpu().numpy())
        out=np.concatenate(outputs);changed=valid[2]!=valid[3]
        plain=float((out[:,0]==valid[2]).mean())
        hard=float((out[changed,0]==valid[2][changed]).mean())
        quality=float(np.average(out[:,1]==valid[4],weights=valid[5]))
        metrics.append([step,plain,hard,quality])
        score=plain+hard+quality
        if score>best:
            best=score
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},HERE/"tutor-student.pt")
        print(metrics[-1],flush=True)
    record=dict(train=len(train[0]),validation=len(valid[0]),disagreement=len(different),
                decisive_disagreement=len(decisive),device=device,history=metrics)
    (HERE/"tutor-student-fit.json").write_text(json.dumps(record,indent=2),encoding="utf8")


if __name__=="__main__":train()
