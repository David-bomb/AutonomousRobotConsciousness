"""Перенос действий с обычных учебных развилок и развилок четвёртой ступени."""
from pathlib import Path
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_detour48 as parent
from service_detour48 import SOURCE,BANK,ONLINE,ONLINE_COLS,FOLDER,SPARE,INIT,BANK4,compact,channels,gap,init,write,validate,starts,logits,verify,policy,WIDTH
from service_nativefork48 import verified,OUT as FORK

OUT=HERE/"mixfork48"
PREVIOUS="drop48"
LR=.0025
STEPS=(16,64,256)
CAPS={"close":.10,"medium":.50,"full":100.}
ARMS={key+mode:(key,w)for key in CAPS for mode,w in (("plain",0.),("lesson",.10))}
ANCHOR=80.

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights=digest(SOURCE/"weights.pt"),source=INIT.relative_to(HERE).as_posix(),
        compression=digest(compact.OUT/"registration.json"),grade=digest(BANK4/"result.json"),forks=digest(FORK/"result.json"),
        code={f:digest(HERE/f)for f in ("service_detour48.py","service_nativefork48.py","service_gradebank48.py","service_compact48.py",
            "service_post48.py","service_postcredit48_v2.py","service_lesson48.py","service_head_training.py","service_window_training.py",
            "own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        baseline=digest(BANK/"0/result.json"),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        freed=SPARE,coefs=WIDTH*2,arms=ARMS,caps=CAPS,anchor=ANCHOR,steps=STEPS,lr=LR,margin=.025,columns=ONLINE_COLS,
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Same frozen 144 after first-action compression as 169. On 960 native train maps, choose one verified rescue per failed map among 155 T-junction alternatives that reach the finish, by smallest original score gap, then earliest. Apply gap ceilings 0.1, 0.5 or none. Preserve successful native post-start actions. Compare with and without auxiliary stage 4, including optional and compulsory train maps. Tied two ReLU units per cardinal direction only. Existing 169 controls, nomination and online GRPO, no stage labels at inference. Repeat best vs direct if >48, verify at 50.")
    course.register(OUT/"registration.json",spec)

def data(device):
    z,(a,b,r),eligible,alt=verified()
    alt=torch.as_tensor(alt,dtype=torch.long)
    eligible=torch.as_tensor(eligible,dtype=torch.long)
    good=eligible[(r[eligible,alt[eligible]]>0)&(z["won"][eligible]==0)]
    deltas=z["q"].gather(1,a[:,None])[:,0]-z["q"].gather(1,alt[:,None])[:,0]
    choice={}
    for i in sorted(good.tolist(),key=lambda i:(float(deltas[i]),i)):
        choice.setdefault(int(z["index"][i]),i)
    take=torch.tensor(list(choice.values()))
    assert len(good)==155 and len(take)==103 and (deltas[take]>=0).all()
    protected=(z["step"]>0)&(z["won"]>0)
    sample=verify()
    f=(sample["step"]>0)&(sample["phase"]==4)
    changed=sample["change"][f]>0
    assert changed.sum()==80 and protected.sum()==18666
    x=torch.cat([z["head"][take],sample["head"][f],z["head"][protected]]).to(device)
    labels=torch.cat([alt[take],sample["action"][f],a[protected]]).to(device)
    assert (x[:,623]==0).all()
    basis=channels(device)
    d=(torch.cat([x,x.new_ones((len(x),1))],1)@basis.permute(1,0,2).reshape(628,-1)).reshape(len(x),4,WIDTH)
    k=len(take)
    end=k+len(changed)
    masks={}
    for key,cap in CAPS.items():
        valid=(deltas[take]<=cap)
        assert valid.any()
        masks[key]=valid.to(device)
    lesson=changed.float()/changed.sum()+8.*(~changed).float()/(~changed).sum()
    return dict(x=x,a=labels,k=k,end=end,d=d,basis=basis,masks=masks,lesson=lesson.to(device),
                change=changed.to(device),rows=take.tolist())

def margins(z,q):
    rate=(gap(q,z["a"])*.5).clamp(min=.005,max=.05)
    rate[:z["k"]]=.025
    rate[z["k"]:z["end"]][z["change"]]=.05
    return rate

def loss(z,q,theta,margin,arm):
    key,aux=ARMS[arm]
    diff=(margin-gap(logits(q,z["d"],theta),z["a"])).relu().square()
    k,e=z["k"],z["end"]
    return diff[:k][z["masks"][key]].mean()+aux*(z["lesson"]*diff[k:e]).sum()+ANCHOR*diff[e:].mean()

@torch.no_grad()
def quality(z,q):
    k,e=z["k"],z["end"]
    right=q.argmax(1)==z["a"]
    return dict(rescues_chosen={key:int(right[:k][valid].sum())for key,valid in z["masks"].items()},
                lesson_turns=int(right[k:e][z["change"]].sum()),other_lesson_changes=int((~right[k:e][~z["change"]]).sum()),
                protected_changes=int((~right[e:]).sum()))

def check():
    torch.set_num_threads(1)
    assert read(SOURCE/"dev-native-cpu-replay.json")["weights"]==digest(SOURCE/"weights.pt")
    z=data("cpu")
    net=policy(SOURCE/"weights.pt","cpu").requires_grad_(False)
    first=starts()
    net.head[2].weight[:,SPARE]=0.
    ref=net.head(first)
    q=net.head(z["x"])
    target=margins(z,q)
    before=quality(z,q)
    assert not any(before["rescues_chosen"].values()) and not any(before[k] for k in ("lesson_turns","protected_changes","other_lesson_changes"))
    checks={}
    for arm in ARMS:
        theta=init("cpu").requires_grad_(True)
        L=loss(z,q,theta,target,arm)
        L.backward()
        assert L>0 and theta.grad.norm()>0 and torch.isfinite(theta.grad).all()
        checks[arm]=dict(loss=float(L.detach()),norm=float(theta.grad.norm()))
    t=torch.linspace(-.2,.3,2*WIDTH).reshape(WIDTH,2)
    write(net,z["basis"],t)
    pred=logits(q,z["d"],t)
    actual=net.head(z["x"])
    assert torch.allclose(pred,actual,atol=2.e-5) and torch.equal(net.head(first),ref)
    validate(net)
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),checks=checks,before=before,
        n={k:int(v.sum())for k,v in z["masks"].items()},selected=z["rows"],protected=len(q)-z["end"],unchanged_start=True,error=float((pred-actual).abs().max())))
    print(read(OUT/"check.json"),flush=True)

def main():
    with patch.multiple(parent,OUT=OUT,PREVIOUS=PREVIOUS,STEPS=STEPS,LR=LR,ARMS=ARMS,register=register,data=data,losses=margins,loss=loss,quality=quality):
        parent.main()

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
