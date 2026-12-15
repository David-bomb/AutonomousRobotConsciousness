"""Синтезировать одну сеть из двух решений 48. Сначала отбор только по учебным поездкам."""
from pathlib import Path
import itertools
import sys
import torch
from unittest.mock import patch
from protocol import HERE,course,digest,read,SEED
import service_head_training as head
import service_window_training as window
from service_radial47 import score,policy,state,TARGET,ONLINE
from service_symmetry47 import COLUMNS
from service_credit47 import load as reference
from service_credit48 import load as fresh
from frontier_data import FOLDER

OUT=HERE/"merge48"
SOURCE=HERE/"runs/grpo-g4-azimuth46-window-16-s95002-elite-transfer/1024"
A=HERE/"runs/grpo-g4-sweep47-rescuet040-64-s95002-elite-transfer/1024"
B=HERE/"runs/gspo-g4-family48-rescue-s95002-leader-native-frontier/1024"
C=HERE/"credit47/rescuehigh/128"
MODELS=[SOURCE,A,B,C]
ONLINE_COLS=list(range(512,544))
LAYER="head.0.weight"
# Weights for directions towards walls, fuel and repairs can vary independently.
PAIR=[(0.,0.),(1.,0.),(0.,1.),(.5,.5),(1.25,0.),(0.,1.25)]
KEYS=list(itertools.product((1,2,3),range(len(PAIR)),range(len(PAIR)),range(len(PAIR))))
CONTROLS=[(1,1,1,1),(2,2,2,2),(3,2,2,2)]
def name(key):
    return "x"+"".join(str(i) for i in key)

def register():
    spec=dict(driver=digest(Path(__file__)),device="cuda",seed=SEED,weights={f.relative_to(HERE).as_posix():digest(f/"weights.pt") for f in MODELS},
        code={f:digest(HERE/f) for f in ("service_near47.py","service_near48.py","service_credit47.py","service_credit48.py","service_radial47.py",
             "service_symmetry47.py","service_head_training.py","service_window_training.py","own_grpo_transfer.py","night.py","objectives.py","pooled_groups.py")},
        banks=[digest(HERE/f"near{n}/result.json") for n in (47,48)],columns=COLUMNS,online_columns=ONLINE_COLS,
        pair=PAIR,controls=CONTROLS,size=len(KEYS),train=digest(FOLDER/"train.json"),held=digest(FOLDER/"probe.json"),
        T=.25,G=4,starts=16,online=ONLINE,online_lr=.000025,epochs=2,
        design="Frozen donor weights at 47, after GRPO at 48, after GSPO at 48 and before GRPO at 48. For wall, fuel and repair inputs independently carry none of the two increments relative to 47, either increment, half of both, or either times 1.25. Choose CNN at agent from one of three 48 donors. No input or architecture change. Rank 648 candidates via train47 and train48 one-deviation returns only. Keep both online donors, pre-GRPO donor, and per CNN type take equal local blend plus best by average soft score at 0.025 and 0.050, and best by first divergent choice using 47 data. Reference return on unchanged tapes. Unknown outcomes receive no positive credit. No dev labels in screening. Each selected network goes through identical GRPO, repeat best vs first donor when >48.")
    course.register(OUT/"registration.json",spec)

def mix(states,key):
    start,a,b,_=states
    new=start.copy()
    w=new[LAYER]=start[LAYER].clone()
    w[:,ONLINE_COLS]=states[key[0]][LAYER][:,ONLINE_COLS]
    for j,k in enumerate(key[1:]):
        cols=COLUMNS[8*j:8*j+8]
        if k<3:
            w[:,cols]=states[k][LAYER][:,cols]
        else:
            x,y=PAIR[k]
            ref=start[LAYER][:,cols]
            w[:,cols]=ref+x*(a[LAYER][:,cols]-ref)+y*(b[LAYER][:,cols]-ref)
    return new

def greedy(q,a,i,r):
    n=len(i)
    new=q.argmax(1)
    ids=torch.arange(n,device=q.device)
    first=torch.full((960,),n,dtype=torch.long,device=q.device)
    first.scatter_reduce_(0,i,torch.where(a==new,n,ids),reduce="amin")
    original=torch.zeros(960,device=q.device)
    original.scatter_add_(0,i,r[ids,a])
    safe=first.clamp(max=n-1)
    return torch.where(first<n,r[safe,new[safe]],original)

def check():
    torch.set_num_threads(1)
    states=[state(f) for f in MODELS]
    assert len(set(KEYS))==648
    for j,path in enumerate(MODELS):
        record=read(path/"dev-native-cpu-replay.json")
        assert record["weights"]==digest(path/"weights.pt") and record["dev"]==(48 if j else 47)
        if j:
            merged=mix(states,CONTROLS[j-1])
            assert all(torch.equal(v,states[j][n]) for n,v in merged.items())
    with patch.object(window,"COLUMNS",COLUMNS+ONLINE_COLS):
        for key in KEYS:
            changes=window.diff(states[0],mix(states,key))
            assert 0<=changes<=128*56
    tests={}
    for path,prepare,n in ((SOURCE,reference,364),(C,fresh,376)):
        z,(a,b,r)=prepare()
        out=greedy(z["q"],a,z["index"],r)
        assert int((out>0).sum())==n
        test=greedy(z["q"].roll(2,dims=1),a,z["index"],r)
        assert torch.equal(test,r[b.unique(),(a[b.unique()]+2)%8])
        tests[path.parent.name]=n
    register()
    course.register(OUT/"check.json",dict(registration=digest(OUT/"registration.json"),cases=len(KEYS),
        controls=True,training_wins=tests,first_divergence=True))
    print(read(OUT/"check.json"),flush=True)

@torch.inference_mode()
def screening():
    file=OUT/"screening.json"
    if file.exists():return read(file)
    states=[{k:v.cuda() for k,v in state(f).items()} for f in MODELS]
    net=policy(SOURCE/"weights.pt","cuda")
    bank=[]
    for prepare in (reference,fresh):
        z,(a,b,r)=prepare()
        bank.append((z["head"].cuda(),z["index"].cuda(),a.cuda(),b.cuda(),r.cuda()))
    results=[]
    for key in KEYS:
        w=mix(states,key)
        net.load_state_dict(w)
        vals=[]
        for x,i,a,b,r in bank:
            q=net.head(x)
            vals.extend([float(score(q,a,b,r,temp=t)) for t in (.025,.050)])
        x,i,a,b,r=bank[0]
        g=greedy(net.head(x),a,i,r)
        results.append(dict(key=key,values=vals,mean=sum(vals)/4,first=float(g.mean()),won=int((g>0).sum())))
    picks=CONTROLS.copy()
    for j in (1,2,3):
        part=[p for p in results if p["key"][0]==j and p["key"] not in CONTROLS]
        for extra in [(j,3,3,3),max(part,key=lambda p:(p["mean"],p["first"]))["key"],max(part,key=lambda p:(p["won"],p["first"],p["mean"]))["key"]]:
            if extra not in picks:picks.append(extra)
    course.register(file,dict(results=results,picks=picks,registration=digest(OUT/"registration.json")))
    return read(file)

def nominate():
    states=[state(f) for f in MODELS]
    choices=screening()
    assert choices["registration"]==digest(OUT/"registration.json")
    results=[]
    for key in choices["picks"]:
        tag=name(key)
        folder=OUT/tag/"0"
        cfg=dict(arm=tag,budget=0,synthesis=key,registration=digest(OUT/"registration.json"))
        course.register(folder/"config.json",cfg)
        net=policy(SOURCE/"weights.pt","cuda")
        net.load_state_dict(mix(states,key))
        s=head.evaluate(net,folder,cfg)
        if tuple(key) in CONTROLS:assert s["dev"]==48
        results.append(dict(arm=tag,step=0,weights=s["weights"],dev=s["dev"],stage=s["stage"],details=key,
                            **{k:s["probe"][k]["wins"] for k in ("native","d32","d16")}))
    nominees={f'merge48-{p["arm"]}-0':p for p in results}
    course.register(OUT/"nominations.json",dict(points=results,nominees=nominees))

def main():
    if TARGET.exists() or (OUT/"complete.json").exists():return
    assert (HERE/"terms48/complete.json").exists() and torch.cuda.is_available()
    torch.set_num_threads(1)
    register()
    check=read(OUT/"check.json")
    assert read(OUT/"admission.json")["check"]==digest(OUT/"check.json") and check["registration"]==digest(OUT/"registration.json")
    with patch.object(window,"COLUMNS",ONLINE_COLS),patch.object(head,"OUT",OUT),patch.object(head,"limited",window.limit),patch.object(head,"diff",window.diff):
        if not (OUT/"nominations.json").exists():nominate()
        nominees=read(OUT/"nominations.json")["nominees"]
        results=[]
        repeat=[]
        for b in ONLINE:
            for tag,p in nominees.items():
                results.append(head.online(tag,p,b,SEED))
                if TARGET.exists():return
        best=max(results,key=lambda x:(x["dev"],x["stage"],-x["budget"]))
        if best["dev"]>48:
            for b in ONLINE:
                for tag in dict.fromkeys(("merge48-x1111-0",best["origin"])):
                    repeat.append(head.online(tag,nominees[tag],b,SEED+1))
                    if TARGET.exists():return
                if b==best["budget"]:break
        course.register(OUT/"complete.json",dict(registration=check["registration"],outcomes=results,repeat=repeat))

if __name__=="__main__":
    if sys.argv[1:]==["--check"]:check()
    elif not sys.argv[1:]:main()
    else: raise SystemExit("Use --check or no arguments")
