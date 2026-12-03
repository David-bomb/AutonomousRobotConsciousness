"""Run one pre-registered phase on explicitly pinned train/dev banks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sys
import traceback
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from policy_impl import HERE,ROOT,G,BASE,Head,Policy,BlindView,MOVES,certificate
from maze.environment import Environment,Status
from maze.levels import Level

RUN=HERE/"runs"
TRAIN=ROOT/"results/E-0020/train-extra/train.jsonl"
DEV=ROOT/"results/E-0018/data/dev.jsonl"
J=ROOT/"results/E-0020/vision/runs/J01t"
REF=G/"runs/G05-u12-dev.jsonl"
BANK={TRAIN:"def95e5a3ab53a8dacf551cd67bcdbda319e6cc96178accf54c803eb730e06ea",
      DEV:"c4dc05ceba00c75b70904efadc36bfd6a0fbb7fc3574ae751117041fe33c3537"}

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def lines(p):return [json.loads(s) for s in p.read_text(encoding="utf-8-sig").splitlines()]
def bank(p):
    assert digest(p)==BANK[p]
    return lines(p)

def codes():
    files=[HERE/n for n in ("cert.cpp","cert.dll","policy_impl.py","run_cert.py","protocol.md","hypothesis.md")]
    files += [G/"guarded"/n for n in ("policy_impl.py","direction_base.py","route_base.py")]
    files += [ROOT/"maze"/(n+".py") for n in ("levels","memory","environment","interface","grid")]
    files += [BASE,ROOT/"results/E-0018/policy.py",ROOT/"results/E-0020/posterior/worlds.cpp"]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in files}

def env_for(c):
    return Environment(Level.parse("\n".join([c["name"],f'{c["fuel"]} {c["health"]}',*c["grid"]])))

def head(path=None):
    torch.set_num_threads(1);torch.manual_seed(33003);net=Head()
    if path:net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    return net

def episode(task):
    c,path,mode,seed=task
    env=env_for(c);policy=Policy(head(path),mode);rng=np.random.default_rng(seed)
    rewards=[];moves=[];original=[];extra=[];xs=[];acts=[];lps=[];at=[]
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);old,t,data=policy.inputs(v);a=old
        if data is not None:
            alt,x,k,r,st,certain=data
            with torch.no_grad():logit=float(policy.head(torch.from_numpy(x)))
            prob=float(torch.tensor(logit,dtype=torch.float64).sigmoid())
            choose=mode=="always" or (mode!="off" and (rng.random()<prob if seed is not None else logit>0))
            if choose:a=alt
            extra.append([env.steps,t,k,r,old,alt,st,certain,round(prob,8),int(choose)])
            if seed is not None:
                xs.append(x);acts.append(float(choose));at.append(env.steps)
                lps.append(np.log(max(1e-14,prob if choose else 1-prob)))
        original.append(str(old));moves.append(str(a))
        prev=max(abs(v.dx),abs(v.dy));f,r=env.refuels,env.repairs
        env.step(MOVES[a]);nxt=max(abs(env.view.dx),abs(env.view.dy))
        term=0 if env.status is Status.RUNNING else (4 if env.status is Status.SUCCESS else -1)
        rewards.append(-.003+.015*(prev-nxt)+.25*((f==0 and env.refuels>0)+(r==0 and env.repairs>0))+term)
    row=dict(name=c["name"],family=c["family"],status=env.status.name,
             success=int(env.status is Status.SUCCESS),steps=env.steps,moves="".join(moves),
             original="".join(original),offers=extra,refuels=env.refuels,repairs=env.repairs)
    if seed is None:return row
    ret=0.;rr=np.zeros(len(rewards),np.float32)
    for i in reversed(range(len(rr))):
        ret=rewards[i]+.99*ret;rr[i]=ret
    row.update(seed=seed,reward=sum(rewards))
    batch=None if not xs else (np.stack(xs),np.array(acts,np.float32),np.array(lps,np.float32),rr[at])
    return row,batch

def evaluate(path,mode,pool,out):
    rows=[]
    with (out/"dev.jsonl").open("x",encoding="utf-8") as f:
        for record in pool.map(episode,[(c,str(path),mode,None) for c in bank(DEV)]):
            f.write(json.dumps(record)+"\n");f.flush();rows.append(record)
    by={}
    for fam in sorted({r["family"] for r in rows}):
        rr=[r for r in rows if r["family"]==fam]
        by[fam]=dict(score=sum(r["success"] for r in rr),offers=sum(len(r["offers"]) for r in rr),
                     accepted=sum(o[-1] for r in rr for o in r["offers"]),
                     maps=sum(r["moves"]!=r["original"] for r in rr))
    result=dict(score=sum(r["success"] for r in rows),families=by,weights=digest(path))
    save(out/"summary.json",result);print(out.name,result["score"],flush=True)
    return rows

def audit_map(task):
    c,tr=task;env=env_for(c);pol=Policy(head())
    wanted=set(np.linspace(0,len(tr["moves"])-1,min(5,len(tr["moves"])),dtype=int))
    panels=[];offer_count=0;bad=0;extra=0;excluded=0;positive=0;unresolved=0;witness=0
    for i,ch in enumerate(tr["moves"]):
        if i in wanted:
            v=BlindView.observe(env.view);old,t,data=pol.inputs(v)
            arr,adr,npos=certificate(v,t);offer_count+=data is not None
            checks=[]
            for k,reading in enumerate((v.fuel_distance,v.repair_distance)):
                if reading is None or reading==0:continue
                for a,m in enumerate(MOVES):
                    dx,dy=m.value
                    if "#" in (v.window[1+dy][1+dx],v.window[1][1+dx],v.window[1+dy][1]):continue
                    n=(v.position[0]+dx,v.position[1]+dy)
                    true_next=env._lengths["FR"[k]].get(n)
                    optimal=true_next==reading-1
                    l,u,st,nodes=map(int,arr[a,k])
                    error=(st==-1 and optimal) or (st==2 and not optimal)
                    excluded+=st==-1;extra+=st==-1 and l<=reading;positive+=optimal
                    witness+=st==2;unresolved+=st==0;bad+=error
                    checks.append([k,a,reading,l,u,st,nodes,true_next,optimal])
            panels.append(dict(step=i,position=v.position,old=old,target=t,
                          offer=None if data is None else [data[0],bool(data[-1])],checks=checks))
        env.step(MOVES[int(ch)])
    assert env.status.name==tr["status"] and env.steps==tr["steps"]
    return dict(name=c["name"],family=c["family"],panels=panels,offers=offer_count,
                excluded=excluded,stronger=extra,optimal=positive,known_witness=witness,unknown=unresolved,bad=bad)

def audit(out,pool):
    source={c["name"]:c for c in bank(TRAIN)};files=sorted(J.glob("shard-*.json"))
    hashes=[digest(p) for p in files]
    assert len(files)==50 and hashlib.sha256(b"".join(bytes.fromhex(d) for d in hashes)).hexdigest()=="fef6f091899a50a4fc49564afeaf6ce868e0c053d59d4bc41a0a9a0e5fc431a3"
    traces=[t for p in files for t in read(p)]
    assert len(traces)==len({t["name"] for t in traces})==1000
    save(out/"trace-input.json",{p.name:d for p,d in zip(files,hashes)})
    counts={};totals=dict.fromkeys(("offers","excluded","stronger","optimal","known_witness","unknown","bad"),0)
    with (out/"truth.jsonl").open("x",encoding="utf-8") as f:
        for row in pool.map(audit_map,[(source[t["name"]],t) for t in traces],chunksize=2):
            f.write(json.dumps(row)+"\n");f.flush()
            counts[row["name"]]=row["offers"]
            for k in totals:totals[k]+=row[k]
    save(out/"offers.json",counts);save(out/"summary.json",totals);print(totals,flush=True)
    assert totals["bad"]==0

def schedule():
    panel=read(RUN/"C01/offers.json");source=bank(TRAIN);rng=random.Random(33003)
    rng.shuffle(source);source={c["name"]:c for c in source}
    ranked=sorted(panel,key=lambda n:(-panel[n],rng.random()))
    blocks=[]
    for i in range(8):
        leading=[n for n in ranked if n in source][:8]
        others=rng.sample([n for n in source if n not in leading],4)
        blocks.append([(source.pop(n),rng.randrange(2**32)) for n in leading+others])
    return blocks

def learn(out,pool,more):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(1.,.25*2**30/torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()
    net=head().cuda();opt=torch.optim.Adam(net.parameters(),lr=.01)
    rng=torch.Generator().manual_seed(33003)
    if more:
        state=torch.load(RUN/"C03P/state.pt",weights_only=True);net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"]);rng.set_state(state["rng"].cpu())
    for i,group in enumerate(schedule(),1):
        if (more and i==1) or (not more and i!=1):continue
        path=out/f"before-{i:02}.pt";torch.save({k:v.cpu() for k,v in net.state_dict().items()},path)
        rr=list(pool.map(episode,[(c,str(path),"full",s) for c,s in group]))
        save(out/f"episodes-{i:02}.json",[r for r,_ in rr]);pieces=[d for _,d in rr if d is not None]
        if not pieces:
            save(out/f"delta-{i:02}.json",dict(panel=0,weight=0,probability=0,changed=0))
            if i==1:raise RuntimeError("no offered actions in first PPO packet")
            continue
        x,a,old,r=[torch.from_numpy(np.concatenate(v)).cuda() for v in zip(*pieces)]
        pars=[p.detach().clone() for p in net.parameters()];before=net(x).detach().sigmoid()
        adv=(r-r.mean())/(r.std(unbiased=False)+1e-8) if len(r)>1 else r
        for e in range(3):
            for ix in torch.randperm(len(a),generator=rng).split(128):
                z=net(x[ix]);lp=-torch.nn.functional.binary_cross_entropy_with_logits(z,a[ix],reduction="none")
                ratio=(lp-old[ix]).exp()
                loss=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
        prob=net(x).detach().sigmoid()
        result=dict(panel=len(x),weight=max(float((p.detach()-v).abs().max()) for p,v in zip(net.parameters(),pars)),
            probability=float((before-prob).abs().max()),changed=int(((before>.5)!=(prob>.5)).sum()),
            peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
            gpu=torch.cuda.get_device_name())
        save(out/f"delta-{i:02}.json",result);print(i,result,flush=True)
        assert result["peak_reserved"]<=.25*2**30
        if i==1:
            assert result["weight"]>0 and result["probability"]>0
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.get_state()),out/"state.pt")
    if more:torch.save({k:v.cpu() for k,v in net.state_dict().items()},out/"frozen.pt")

def execute(stage,out,pool):
    save(out/"inputs.json",codes())
    if stage=="C00":
        path=out/"initial.pt";torch.save(head().state_dict(),path);rows=evaluate(path,"off",pool,out)
        ref={r["name"]:r for r in lines(REF)}
        wrong=[r["name"] for r in rows if any(r[k]!=ref[r["name"]][k] for k in ("moves","steps","status","refuels","repairs"))]
        save(out/"comparison.json",dict(wrong=wrong,reference=digest(REF)));assert not wrong and len(rows)==len(ref)==100
    elif stage=="C01":audit(out,pool)
    elif stage=="C02":evaluate(RUN/"C00/initial.pt","full",pool,out)
    elif stage in ("C03P","C03T"):learn(out,pool,stage=="C03T")
    elif stage in ("C04","C05"):evaluate(RUN/"C03T/frozen.pt","always" if stage=="C05" else "full",pool,out)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices="C00 C01 C02 C03P C03T C04 C05".split());cli.add_argument("--id")
    cli.add_argument("--workers",type=int,default=3);args=cli.parse_args()
    out=RUN/(args.id or args.stage);out.mkdir(parents=True,exist_ok=False)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:execute(args.stage,out,pool)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
