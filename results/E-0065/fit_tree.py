import argparse
from functools import lru_cache
import multiprocessing
import traceback
from data import HERE,RUNS,lines,log,read,save,sha
from policy_impl import initial,load_net,np,torch
from tree import Belief,layout,log_partition


def examples(split):
    root=RUNS/"MT01";source=root/(split+".jsonl")
    assert sha(source)==read(root/"summary.json")["hashes"][split]
    return lines(source)


def arrays(e):
    f,reason=layout(tuple(e["memory"]),e["goal"])
    assert reason=="tree" and f.ncomp==e["components"]
    y=np.isin(f.door,e["tree_doors"])
    assert y.sum()==f.ncomp-1
    return f,y


def loss(f,y,model,device):
    feats=torch.from_numpy(f.features).to(device)
    if model is not None: s=model(feats).double()
    else: s=torch.zeros(len(y),dtype=torch.float64,device=device)
    a,b=[torch.as_tensor(z,device=device,dtype=torch.long) for z in (f.edge_a,f.edge_b)]
    mask=torch.as_tensor(y,device=device)
    return (log_partition(f.ncomp,a,b,s)-s[mask].sum())/max(1,f.ncomp-1),s


def train(phase,out):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.8*1024**3/torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    pilot=phase=="MT02P"
    net=initial() if pilot else load_net(RUNS/"MT02P/model.pt")
    model=net.tree.cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    rng=np.random.default_rng(6502)
    if not pilot:
        chk=torch.load(RUNS/"MT02P/resume.pt",map_location="cuda",weights_only=True)
        opt.load_state_dict(chk["adam"]);rng.bit_generator.state=chk["rng"]
    data=[(r["name"],[e for e in r["events"] if e.get("components",0)>1]) for r in examples("train")]
    data=[(n,es) for n,es in data if es]
    @lru_cache(maxsize=32)
    def item(i,j):return arrays(data[i][1][j])
    for u in ([1] if pilot else range(2,161)):
        names=[];values=[];probes=[]
        opt.zero_grad()
        for _ in range(4):
            i=int(rng.integers(len(data)));j=int(rng.integers(len(data[i][1])))
            f,y=item(i,j)
            nll,s=loss(f,y,model,"cuda")
            (nll/4).backward()
            probes.append((torch.from_numpy(f.features).cuda(),s.detach()))
            names.append([data[i][0],data[i][1][j]["step"]]);values.append(float(nll.detach()))
        grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True))
        opt.step()
        with torch.no_grad():
            shift=max(float((model(x).double()-s).abs().max()) for x,s in probes)
        peak=torch.cuda.max_memory_reserved()
        log(out/"updates.jsonl",dict(update=u,names=names,nll=values,gradient=grad,max_logw_delta=shift,peak=peak))
        if peak>.8*1024**3 or (pilot and (grad<=0 or shift<=0)):
            raise RuntimeError("CUDA tree learning diagnostic failed")
    net.tree.cpu()
    torch.save(net.state_dict(),out/"model.pt")
    torch.save(dict(adam=opt.state_dict(),rng=rng.bit_generator.state),out/"resume.pt")
    save(out/"summary.json",dict(update=u,weights=sha(out/"model.pt"),peak=peak,usable_maps=len(data)))


def held_setup(path):
    global NET
    torch.set_num_threads(1);NET=load_net(path)


@torch.no_grad()
def held_map(r):
    events=[]
    for e in r["events"]:
        if e.get("components",0)<=1:continue
        f,y=arrays(e)
        u=Belief(f,NET.tree,True); l=Belief(f,NET.tree,False)
        nllu=loss(f,y,None,"cpu")[0].item()
        nlll=loss(f,y,NET.tree,"cpu")[0].item()
        pred=[]
        for target,action in e["addresses"]:
            pos=e["pos"];readings=tuple(e["readings"])
            a,b=[m.mass(pos,target,readings,False) for m in (u,l)]
            s=l.mass(pos,target,readings,True)
            if a is None:
                assert b is None and s is None
                continue
            pred.append(dict(target=target,true=action,external=not a[1],matches=s[2],
               probabilities=[x[0].tolist() for x in (a,b,s)],actions=[int(x[0].argmax()) for x in (a,b,s)]))
        events.append(dict(step=e["step"],ncomp=f.ncomp,nll_uniform=nllu,nll_learned=nlll,predictions=pred))
    return dict(name=r["name"],family=r["family"],events=events)


def held(out):
    vals=[]; accuracy=[];correct=np.zeros(3,int); changes=np.zeros(2,int); n=matches=0
    with multiprocessing.get_context("spawn").Pool(2,initializer=held_setup,initargs=(RUNS/"MT02T/model.pt",)) as pool:
        for row in pool.imap(held_map,examples("held")):
            log(out/"maps.jsonl",row)
            if row["events"]:
                vals.append(np.mean([[e["nll_uniform"],e["nll_learned"]] for e in row["events"]],axis=0))
            ext=[p for e in row["events"] for p in e["predictions"] if p["external"]]
            if ext:
                aa=np.array([p["actions"] for p in ext]); labels=np.array([p["true"] for p in ext])[:,None]
                correct+=(aa==labels).sum(0);n+=len(ext);accuracy.append((aa==labels).mean(0))
                changes+=np.array([(aa[:,0]!=aa[:,1]).sum(),(aa[:,1]!=aa[:,2]).sum()])
                matches+=sum(p["matches"]>0 for p in ext)
    save(out/"summary.json",dict(NLL_maps=len(vals),nll=np.mean(vals,axis=0).tolist() if vals else None,
        external_maps=len(accuracy),external=n,correct=correct.tolist(),map_accuracy=np.mean(accuracy,axis=0).tolist() if accuracy else None,
        action_changes=changes.tolist(),at_least_one_match=matches,raw=sha(out/"maps.jsonl")))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase",choices=("MT02P","MT02T","MT02H"));phase=p.parse_args().phase
    out=RUNS/phase;out.mkdir(exist_ok=False)
    try:
        if phase=="MT02H":held(out)
        else:train(phase,out)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
