"""CT01 teacher-only native labels, physical imitation and paired episodic CUDA RL."""
import itertools
import math
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
import torch
from run import (OUT,OLD,D,Model,Policy,Environment,Status,BlindView,MOVES,bank,source,rows,read,save,
                 sha,append,split,init,pool,load,cached,checkpoint,dev,ride,outcome,shutil,OLD_TRIPS)
from policy_impl import evaluate_worlds,channels
from maze.grid import cell,destination

def true_next(scene,v,a):
    grid=scene.level.grid;x,y=destination(grid,v.position,MOVES[a]) or v.position
    k=sum(1<<(3*i+j) for i in range(3) for j in range(3) if cell(grid,x-1+j,y-1+i)!="#")
    return [k,scene._lengths["F"].get((x,y),-1),scene._lengths["R"].get((x,y),-1)]

def map_job(job):
    case,rec,group=job
    net=cached("before.pt");actor=Policy(net);e=Environment(case[2]);step_set=set(rec["snapshots"])
    grid=np.array([list(row) for row in e.level.grid]);board=grid!="#";kind=(grid=="F").astype(np.uint8)+2*(grid=="R")
    w=board.shape[1];gx,gy=e.level.goal;goal=gy*w+gx;reports=[];samples=[];panels=[]
    for step,act in enumerate(rec["moves"]):
        if step in step_set:
            v=BlindView.observe(e.view);z,b,t,o,c,groups=actor.inputs(v,True)
            legal=b>-999
            ids=np.flatnonzero(legal)
            pos=v.position[1]*w+v.position[0]
            teach=evaluate_worlds([board],kind,pos,goal,[[e.fuel,e.health,e.steps%2]])
            scores=teach.first[0,0]
            label=legal & (scores>=scores[legal].max()-1e-5)
            y=(label/label.sum()).astype(np.float32)
            truth=np.array([true_next(e,v,a) for a in range(8)])
            assert np.array_equal(truth,teach.keys[0])
            sample=dict(name=rec["name"],family=rec["family"],step=step,allowed=ids.tolist(),covered=t is not None,
                        teacher=y.tolist(),next_true=truth.tolist(),true_scores=scores.tolist(),
                        true_terminal=teach.terminal[0,0].tolist())
            if t is not None:
                clair=t.u.max(axis=-1).mean((0,1),dtype=np.float64)
                assert np.all(o<=c+1e-5) and np.all(c<=clair+1e-5)
                identical=t.keys==truth[None]
                # In each coarse class, count how many physically distinct geometries are present.
                sing=[sum(s==1 for s in g)/max(1,len(g)) for g in groups]
                best=lambda arr:int(ids[np.argmax(arr[ids])])
                sample.update(worlds=len(t.keys),open=o.tolist(),contingent=c.tolist(),clair=clair.tolist(),
                       win=identical[:,:,0].any(0).tolist(),sensors=identical[:,:,1:].all(-1).any(0).tolist(),
                       match=identical.all(-1).any(0).tolist(),live_match=(identical.all(-1)&(t.terminal==0).any(1)).any(0).tolist(),
                       sizes=groups,singletons=sing,first=[best(x) for x in (o,c,clair)])
                panels.append((t.u,t.keys))
            else:
                panels.append((np.empty((0,8,8,8),np.float32),np.empty((0,8,3),np.int32)))
            samples.append((z,b,y));reports.append(sample)
        e.step(MOVES[int(act)])
    assert e.status is not Status.RUNNING and e.steps==rec["steps"] and e.status.name==rec["status"]
    assert e.refuels==rec["refuels"] and e.repairs==rec["repairs"] and len(reports)==len(step_set)
    return reports,samples,panels

def diagnostic(rr):
    groups=defaultdict(list)
    for r in rr:groups[r["name"]].append(r)
    by_family={n:v[0]["family"] for n,v in groups.items()}
    def section(names):
        metrics=defaultdict(lambda:defaultdict(list))
        for name in names:
            def add(k,v):metrics[k][name].append(v)
            for x in groups[name]:
                ids=x["allowed"];ok=x["covered"];add("panel_snapshot",ok)
                for a in ids:add("joint_all",ok and x["match"][a])
                if not ok:continue
                o,c,p=[np.array(x[k]) for k in ("open","contingent","clair")]
                add("some_voi",max((c-o)[ids])>1e-5);add("some_clair_gap",max((p-c)[ids])>1e-5)
                add("root_switch",x["first"][0]!=x["first"][1]);add("worlds",x["worlds"])
                add("oracle_teacher_open",x["teacher"][x["first"][0]]>0)
                add("oracle_teacher_contingent",x["teacher"][x["first"][1]]>0)
                for a in ids:
                    for m,k in (("joint_covered","match"),("window","win"),("sensors","sensors"),("singleton_groups","singletons")):add(m,x[k][a])
                    if not x["true_terminal"][a]:add("joint_true_live",x["live_match"][a])
                    add("voi",c[a]-o[a]);add("clair_gap",p[a]-c[a]);add("positive_action",c[a]-o[a]>1e-5)
                    add("obs_groups",len(x["sizes"][a]))
        return {k:dict(maps=len(v),n=sum(map(len,v.values())),value=float(np.mean([np.mean(a) for a in v.values()]))) for k,v in metrics.items()}
    assert len(groups)==160
    ex=[]
    for x in rr:
        if x["covered"] and x["first"][1]!=x["first"][0] and (not x["match"][x["first"][1]] or not x["teacher"][x["first"][1]]):
            ex.append(x)
            if len(ex)==8:break
    save("CT01-counterexamples.json",ex)
    save("CT01-summary.json",dict(maps=len(groups),snapshots=len(rr),covered=sum(x["covered"] for x in rr),positive=int(sum(bool(x["covered"] and max(np.subtract(x["contingent"],x["open"])[x["allowed"]])>1e-5) for x in rr)),
       sections={"all":section(list(groups)),**{f:section([n for n in groups if by_family[n]==f]) for f in set(by_family.values())}}))
def CT01():
    chosen=split();cases=bank("T01");assert sha(OLD/"DS01-trips.jsonl")==OLD_TRIPS
    records={r["name"]:r for r in rows(OLD/"DS01-trips.jsonl")}
    with pool() as ex:
        for group in ("diagnostic","fit"):
            rr=[]
            for start in range(0,len(chosen[group]),25):
                names=chosen[group][start:start+25]
                samples=[];panels=[]
                for name,(obs,ss,dd) in zip(names,ex.imap(map_job,[(cases[n],records[n],group) for n in names]),strict=True):
                    assert all(v["name"]==name for v in obs)
                    for x in obs:append("CT01-"+group+".jsonl",x)
                    if group=="diagnostic":rr.extend(obs)
                    samples.extend(ss);panels.extend(dd)
                a,b,y=map(np.stack,zip(*samples))
                f=OUT/f"CT01-{group}-{start:04}.npz"
                offsets=np.r_[0,np.cumsum([len(v[0]) for v in panels])]
                np.savez_compressed(f,x=a,b=b,y=y,offsets=offsets,u=np.concatenate([v[0] for v in panels]),keys=np.concatenate([v[1] for v in panels]))
                append("CT01-shards.jsonl",dict(group=group,file=f.name,sha256=sha(f),names=names,snapshots=len(samples)))
                print(group,start+len(names),flush=True)
            if group=="diagnostic":diagnostic(rr)

def training():
    series=[x for x in rows(OUT/"CT01-shards.jsonl") if x["group"]=="fit"]
    assert [n for s in series for n in s["names"]]==split()["fit"]
    arrays=[[],[],[]]
    for s in series:
        p=OUT/s["file"];assert sha(p)==s["sha256"]
        with np.load(p) as data:
            for a,k in zip(arrays,("x","b","y")):a.append(data[k])
    return [torch.from_numpy(np.concatenate(a)) for a in arrays]

def CT02():
    torch.manual_seed(62002);rng=np.random.default_rng(62002);net=load("before.pt","cuda");x,b,y=training()
    # Initialize the trainable head using this stage's seed and retain zero initial output.
    for layer in net.head:
        if isinstance(layer,torch.nn.Linear):layer.reset_parameters()
    torch.nn.init.zeros_(net.head[-1].weight);torch.nn.init.zeros_(net.head[-1].bias)
    opt=torch.optim.AdamW(net.head.parameters(),lr=.001,weight_decay=.0001)
    for ep in range(1,13):
        total=0.;correct=0
        for ids in np.array_split(rng.permutation(len(y)),np.arange(128,len(y),128)):
            logits=net(x[ids].cuda(),b[ids].cuda());ys=y[ids].cuda()
            loss=-(logits.log_softmax(-1)*ys).sum(-1).mean();opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.head.parameters(),1.)
            old=net.head[-1].weight.detach().clone() if ep==1 and total==0 else None
            opt.step()
            if old is not None:save("CT02-pilot.json",dict(device=str(net.head[-1].weight.device),grad=float(norm),delta=(old-net.head[-1].weight).norm().item(),peak=torch.cuda.max_memory_reserved()))
            total+=loss.item()*len(ids);correct+=int((ys.gather(1,logits.argmax(-1,keepdim=True))>0).sum())
        append("CT02-learning.jsonl",dict(epoch=ep,n=len(y),loss=total/len(y),top1=correct/len(y)))
        checkpoint(net,"CT02-latest.pt")
    best=-1
    with pool() as ex:
        for gain in (.5,1.):
            tag=f"CT02-g{int(gain*100):02}";net.gain.fill_(gain);checkpoint(net,tag+".pt")
            sc=dev(ex,tag,tag+".pt")
            if sc>best:
                best=sc;shutil.copyfile(OUT/(tag+".pt"),OUT/"supervised.pt")
                save("CT02-selected.json",dict(tag=tag,score=sc,gain=gain,sha256=sha(OUT/"supervised.pt")))

def reward(r):
    return r["success"]+.04*((r["refuels"]>0)+(r["repairs"]>0))-.0005*min(r["steps"],400)
def paired(job):
    case,weight,seed=job
    base=ride(case,"supervised.pt","contingent")[0]
    row,h=ride(case,weight,"contingent",seed)
    return dict(**row,control=base,seed=seed,advantage=reward(row)-reward(base),sampled_return=reward(row),baseline_return=reward(base)),h
def update(net,opt,episodes,pilot):
    samples=[];advantages=[]
    for r,h in episodes:
        samples.extend(h);advantages.extend([r["advantage"]/math.sqrt(len(h))/len(episodes)]*len(h))
    x,b,actions=map(np.asarray,zip(*samples));adv=np.array(advantages,np.float32)
    def logits(ids):return net(torch.as_tensor(x[ids],device="cuda"),torch.as_tensor(b[ids],device="cuda"))/.8
    inds=np.flatnonzero((b>-999).sum(-1)>1)
    probe=inds[np.linspace(0,len(inds)-1,min(len(inds),256),dtype=int)] if len(inds) else [0]
    with torch.no_grad():oldprob=logits(probe).softmax(-1);old=torch.cat([p.detach().flatten() for p in net.head.parameters()]).clone()
    def backward(scale):
        opt.zero_grad(set_to_none=True)
        for i in range(0,len(adv),192):
            sl=slice(i,i+192);act=torch.as_tensor(actions[sl,None],device="cuda")
            lp=logits(sl).log_softmax(-1).gather(-1,act).squeeze(1)
            (-(lp*torch.as_tensor(adv[sl],device="cuda")*scale).sum()).backward()
        return math.sqrt(sum(p.grad.detach().square().sum().item() for p in net.head.parameters()))
    zero=backward(0.) if pilot else None
    grad=backward(1.);torch.nn.utils.clip_grad_norm_(net.head.parameters(),1.);opt.step()
    with torch.no_grad():
        prob=logits(probe).softmax(-1);new=torch.cat([p.detach().flatten() for p in net.head.parameters()])
    return dict(device=str(new.device),n=len(adv),nonzero=sum(r["advantage"]!=0 for r,_ in episodes),zero=zero,
        grad=grad,shift=(new-old).norm().item(),prob_delta=(prob-oldprob).abs().max().item(),
        changed=(prob.argmax(-1)!=oldprob.argmax(-1)).sum().item(),probe=len(probe),peak=torch.cuda.max_memory_reserved())
def reinforce(stage):
    assert read("CT01-summary.json")["positive"]>0
    start,stop=(1,2) if stage=="CT03p" else (3,16)
    torch.manual_seed(62003);names=split()["rl"];cases=bank("T01")
    weight="supervised.pt" if start==1 else "CT03p-u02.pt"
    m=load(weight,"cuda");opt=torch.optim.AdamW(m.head.parameters(),lr=.0002,weight_decay=.0001)
    if start==3:opt.load_state_dict(torch.load(OUT/"CT03p-u02-opt.pt",map_location="cuda",weights_only=True))
    best=-1 if start==1 else read("CT03-selected.json")["score"]
    with pool() as ex:
        for i in range(start,stop+1):
            jobs=[(cases[n],weight,int(np.random.SeedSequence([62003,i,j]).generate_state(1)[0])) for j,n in enumerate(names[(i-1)*16:i*16])]
            episodes=[]
            for r,h in ex.imap(paired,jobs):
                append(stage+"-train.jsonl",dict(batch=i,**r));episodes.append((r,h))
            stat=update(m,opt,episodes,i<=2);tag=f"{stage}-u{i:02}";weight=tag+".pt"
            checkpoint(m,weight);torch.save(opt.state_dict(),OUT/(tag+"-opt.pt"))
            append(stage+"-updates.jsonl",dict(batch=i,**stat));print(tag,stat["grad"],stat["prob_delta"],flush=True)
            if i==2:
                stats=rows(OUT/"CT03p-updates.jsonl")
                assert all(z["zero"]==0 for z in stats) and any(min(z[k] for k in ("grad","prob_delta","shift","nonzero"))>0 for z in stats)
            if i in (2,8,16):
                sc=dev(ex,tag,weight)
                if sc>best:
                    best=sc;shutil.copyfile(OUT/weight,OUT/"frozen.pt")
                    save("CT03-selected.json",dict(tag=tag,score=sc,batch=i,sha256=sha(OUT/"frozen.pt")))
    if stop==16:
        from report import handoff
        handoff()
def CT03p():reinforce("CT03p")
def CT03():reinforce("CT03")
def CT04():
    with pool() as ex:dev(ex,"CT04-open","frozen.pt","open")
    from report import summarize
    summarize()
