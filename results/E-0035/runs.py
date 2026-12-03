"""One registered E-0035 phase. New directories prevent overwriting earlier attempts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random,sys,traceback
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
sys.path.insert(0,str(HERE))
import labels,train

def episode(task):
    c,path,mode,seed=task
    env=env_for(c);net=init(path);pol=Policy(net,mode);rng=np.random.default_rng(seed)
    rewards=[];moves=[];targets=[];heights=[];changes=0;returns=[]
    stage_m=None;stage_t=None;positions=set();fixed_positions=set();prev_next=None
    stale=constant=finite=errors=across=degenerate=terminal=unreachable=identity_bad=0
    min_drop=None;max_identity=0.;max_across=0.;check=None
    tensors=[];act=[];oldp=[];at=[]
    while env.status is Status.RUNNING:
        v=BlindView.observe(env.view);t,inputs,old=pol.inputs(v)
        pair,pre,tie,mask=inputs;p=v.position[1]*len(v.memory[0])+v.position[0]
        if v.memory!=stage_m:
            positions.clear();fixed_positions.clear()
        if t!=stage_t:
            changes+=int(stage_t is not None)
            fixed_positions.clear()
        stale+=v.position in positions;constant+=v.position in fixed_positions
        positions.add(v.position);fixed_positions.add(v.position)
        z,h=pol.logits(v)
        valid=mask.any() and pre[0].min()<INF
        if not valid:
            a=old;degenerate+=1
        elif seed is None:a=int(z.argmax())
        else:
            prob=np.exp(z.astype(np.float64)-z.max());prob[~mask]=0;prob/=prob.sum()
            a=int(rng.choice(8,p=prob))
            at.append(env.steps);act.append(a);oldp.append(float(np.log(prob[a])))
            tensors.append((pair,pre[None],tie[None],mask[None],np.zeros(1,np.uint8),
                        np.zeros(len(pair),np.float32),np.ones(1,bool)))
        if mode in ("no_sensors","no_neighbors") and check is None:
            regular=Policy(net);other_t,oi,_=regular.inputs(v);_,other_h=regular.logits(v)
            check=dict(same_target=t==other_t,same_pairs=np.array_equal(pair,oi[0]),
                       h_error=float(np.abs(h-other_h).max()))
            assert check["same_target"] and check["same_pairs"] and check["h_error"]<1e-5
        if stage_t==t and v.memory==stage_m and prev_next is not None:
            across+=1;max_across=max(max_across,abs(float(h[0])-prev_next))
        terminal_now=(pre[0]==0).any()
        terminal+=int(terminal_now);unreachable+=int(pre[0,-1]>=INF)
        if valid and not terminal_now:
            finite+=1
            err=abs(float(h[0])-1-float(h[1:][mask].min()))
            max_identity=max(max_identity,err);identity_bad+=err>.0001
            drop=float(h[0]-h[1+a]);min_drop=drop if min_drop is None else min(min_drop,drop)
            errors+=int(drop<.825-.0001)
        stage_m=v.memory;stage_t=t;prev_next=float(h[1+a]) if valid else None
        moves.append(str(a));targets.append(t);heights.append([round(float(h[0]),4),round(float(h[1+a]),4)])
        before=max(abs(v.dx),abs(v.dy));f,r=env.refuels,env.repairs
        env.step(MOVES[a]);after=max(abs(env.view.dx),abs(env.view.dy))
        term=0 if env.status is Status.RUNNING else (4 if env.status is Status.SUCCESS else -1)
        rewards.append(-.003+.015*(before-after)+.25*((f==0 and env.refuels>0)+(r==0 and env.repairs>0))+term)
    row=dict(name=c["name"],family=c["family"],status=env.status.name,success=int(env.status is Status.SUCCESS),
             steps=env.steps,moves="".join(moves),targets=targets,heights=heights,
             refuels=env.refuels,repairs=env.repairs,changes=changes,stale_revisits=stale,
             same_target_revisits=constant,finite=finite,descent_errors=errors,min_drop=min_drop,
             identity_errors=identity_bad,max_identity_error=max_identity,stable_transitions=across,
             max_stable_error=max_across,no_finite=degenerate,terminal=terminal,target_outside_known=unreachable,
             ablation_control=check)
    if seed is None:return row
    rr=np.zeros(len(rewards),np.float32);val=0.
    for i in reversed(range(len(rr))):
        val=rewards[i]+.99*val;rr[i]=val
    row.update(seed=seed,reward=sum(rewards))
    return row,tensors,act,oldp,rr[at]

def evaluate(out,path,mode,pool):
    rows=[]
    with (out/"dev.jsonl").open("x",encoding="utf-8") as f:
        for record in pool.map(episode,[(c,str(path),mode,None) for c in bank(DEV)]):
            f.write(json.dumps(record)+"\n");f.flush();rows.append(record)
    by={}
    for fam in sorted({r["family"] for r in rows}):
        rr=[r for r in rows if r["family"]==fam]
        by[fam]=dict(score=sum(r["success"] for r in rr),stale=sum(r["stale_revisits"] for r in rr),
                     fixed=sum(r["same_target_revisits"] for r in rr))
    result=dict(score=sum(r["success"] for r in rows),families=by,weights=sha(path),
        min_descent=min(r["min_drop"] for r in rows if r["min_drop"] is not None),
        max_bellman_error=max(r["max_identity_error"] for r in rows),max_stable_error=max(r["max_stable_error"] for r in rows))
    for k in ("finite","descent_errors","identity_errors","stable_transitions","same_target_revisits",
              "stale_revisits","no_finite","terminal","target_outside_known","changes"):
        result[k]=sum(r[k] for r in rows)
    save(out/"summary.json",result);print(out.name,result["score"],result["descent_errors"],flush=True)

def schedule():
    held=set(split()["held"]);by={};rng=random.Random(35005)
    for c in bank(TRAIN):
        if c["name"] not in held:by.setdefault(c["family"],[]).append(c)
    for cases in by.values():rng.shuffle(cases)
    return [[(by[f].pop(),rng.randrange(2**32)) for f in sorted(by)] for i in range(10)]

def learn(out,pool,more):
    gpu();net=init(RUN/"P03D/frozen.pt").cuda();opt=torch.optim.Adam(net.parameters(),lr=.0005)
    gen=torch.Generator().manual_seed(35005)
    if more:
        state=torch.load(RUN/"P05P/state.pt",weights_only=True);net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"]);gen.set_state(state["rng"].cpu())
    for it,group in enumerate(schedule(),1):
        if (more and it==1) or (not more and it!=1):continue
        path=out/f"before-{it:02}.pt";torch.save({k:v.cpu() for k,v in net.state_dict().items()},path)
        rr=list(pool.map(episode,[(c,str(path),"full",s) for c,s in group]))
        save(out/f"episodes-{it:02}.json",[row[0] for row in rr])
        panel=[v for row in rr for v in row[1]]
        a,old,returns=[torch.as_tensor(np.concatenate([row[j] for row in rr]),device="cuda") for j in (2,3,4)]
        adv=(returns-returns.mean())/(returns.std(unbiased=False)+1e-8)
        chosen=pack(panel[:min(64,len(panel))])[:4]
        pars=[p.detach().clone() for p in net.parameters()]
        with torch.no_grad():before=net(*chosen)[0].softmax(-1)
        audit_ratio=None
        for e in range(3):
            for ix in torch.randperm(len(a),generator=gen).split(64):
                batch=pack([panel[k] for k in ix.tolist()])
                z=net(*batch[:4],softgrad=True)[0][:,0]
                lp=z.log_softmax(-1).gather(1,a[ix,None]).squeeze(1)
                ratio=(lp-old[ix]).exp()
                if audit_ratio is None:audit_ratio=float((ratio.detach()-1).abs().max())
                loss=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
        with torch.no_grad():after=net(*chosen)[0].softmax(-1)
        evidence=pilot(net,before,after,pars);evidence.update(panel=len(chosen[0]),steps=len(panel),initial_ratio_error=audit_ratio)
        save(out/f"delta-{it:02}.json",evidence);print(it,evidence,flush=True)
        assert evidence["peak_reserved"]<=.45*2**30
        if it==1:
            assert evidence["weight"]>0 and evidence["probability"]>0
            torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=gen.get_state()),out/"state.pt")
    if more:torch.save({k:v.cpu() for k,v in net.state_dict().items()},out/"frozen.pt")

def execute(stage,out,pool):
    save(out/"inputs.json",codes())
    if stage=="P00":
        path=out/"initial.pt";torch.save(init().state_dict(),path);evaluate(out,path,"full",pool)
    elif stage=="P01":labels.run(out,pool)
    elif stage in ("P02P","P02R","P03R","P03D"):train.run(stage,out)
    elif stage in ("P04R","P04D"):evaluate(out,RUN/("P03"+stage[-1])/"frozen.pt","full",pool)
    elif stage in ("P05P","P05T"):learn(out,pool,stage=="P05T")
    elif stage in ("P06","P07S","P07N"):
        mode={"P06":"full","P07S":"no_sensors","P07N":"no_neighbors"}[stage]
        evaluate(out,RUN/"P05T/frozen.pt",mode,pool)
    else:raise ValueError(stage)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices="P00 P01 P02P P02R P03R P03D P04R P04D P05P P05T P06 P07S P07N".split())
    cli.add_argument("--id");cli.add_argument("--workers",type=int,default=3);args=cli.parse_args()
    out=RUN/(args.id or args.stage);out.mkdir(parents=True,exist_ok=False)
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:execute(args.stage,out,pool)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
