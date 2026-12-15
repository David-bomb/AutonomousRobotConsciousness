import argparse
from collections import Counter

from common import *
from metric import Encoder,MODES
from scipy.sparse.csgraph import dijkstra
from torch.nn import functional as F


def correct_steps(pred,true,nbs):
    eligible=np.isfinite(true[:,0])&(true[:,0]>0)&(pred[:,0]<1e4)
    if not nbs:return 0,0,0
    valid=np.isfinite(true[:,1:1+nbs])&(pred[:,1:1+nbs]<1e4)
    exact=valid&(true[:,1:1+nbs]+1==true[:,0,None])
    eligible &= exact.any(axis=1)
    costs=np.where(valid,pred[:,1:1+nbs],np.inf)
    chosen=np.argmin(costs,axis=1)
    return int(exact[np.arange(len(exact)),chosen][eligible].sum()),int(eligible.sum()),int((exact.sum(1)[eligible]>1).sum())


def active_lengths(board,penalty,targets,positions):
    sources=board.sites[targets]
    predicted,pred=dijkstra(board.graph(penalty.detach().cpu().numpy()),indices=sources,return_predecessors=True)
    rows=np.repeat(np.arange(len(sources)),len(positions));loc=np.tile(positions,len(sources))
    path,bags=board.traces(pred,rows,loc,sources=sources)
    device=penalty.device
    index=torch.as_tensor(path,device=device)
    groups=torch.as_tensor(bags,device=device)
    flat=penalty.new_zeros(len(loc)).index_add(0,groups,1+penalty[index])
    return flat.view(len(sources),len(positions)),predicted[:,positions]


def objective(board,view,penalty,targets,truth):
    positions,gt,nbs=queries(view,board,truth,targets)
    active,raw=active_lengths(board,penalty,targets,positions)
    mask=np.isfinite(gt)&np.isfinite(raw)
    if not mask.any():raise ValueError("no finite distance")
    safe=np.where(mask,gt,0.)
    y=torch.as_tensor(safe,device=active.device);valid=torch.as_tensor(mask,device=active.device)
    error=(active-y)/(1+y).sqrt()
    loss=F.smooth_l1_loss(error[valid],torch.zeros_like(error[valid]))
    pair=valid[:,1:1+nbs]&valid[:,0,None]&(y[:,0,None]>0)
    if pair.any():
        diff=(active[:,1:1+nbs]-active[:,0,None])-(y[:,1:1+nbs]-y[:,0,None])
        loss=loss+1.5*F.smooth_l1_loss(diff[pair],torch.zeros_like(diff[pair]))
    return loss,raw


@torch.no_grad()
def metrics(m,data,ids,modes,out,tag,zero=False):
    totals={key:Counter() for key in modes}
    for i in ids:
        sites,truth=data.truth(i);ns=data.index[i]["samples"]
        report={key:Counter() for key in modes}
        enc_base=Encoder(m,"off") if zero else None
        enc_zero=Encoder(m,"learned") if zero else None
        for t in (ns//4,3*ns//4):
            view=data.view(i,t);x,y=view.position;w=len(view.memory[0])
            board=Board(view.memory,(y+view.dy)*w+x+view.dx)
            if not np.array_equal(sites,board.sites):raise ValueError("site order")
            targets=np.arange(len(sites));positions,gt,nbs=queries(view,board,truth,targets)
            estimate=board.penalties(m.cost).cpu().numpy()
            if zero:
                v1,p1=enc_base.encode(view);v2,p2=enc_zero.encode(view)
                l1=m.route(torch.from_numpy(v1),torch.from_numpy(p1))
                l2=m.route(torch.from_numpy(v2),torch.from_numpy(p2))
                if not torch.equal(l1,l2) or not np.array_equal(v1,v2) or not np.array_equal(p1,p2):
                    raise ValueError(("zero CNN differs",i,t,(l1-l2).abs().max()))
            for mode in modes:
                state=report[mode]
                penalty=board.penalty if mode=="initial" else estimate
                if mode.startswith("half"):penalty=.5*(penalty+board.penalty)
                field,scale=board.field(penalty,int(positions[0]),(view.fuel_distance,view.repair_distance),"calibrated" in mode)
                pred=field[:,positions];mask=np.isfinite(gt)&(pred<1e4)
                hit,den,ties=correct_steps(pred,gt,nbs)
                sel=mask.copy();sel[:,:1+nbs]=False
                state.update(examples=1,hits=hit,firsts=den,ties=ties,
                             skipped_firsts=len(sites)-den,skipped_pairs=int((~mask).sum()),pairs=int(mask.sum()),
                             mae_sum=float(np.abs(pred[mask]-gt[mask]).sum()),
                             intersite_pairs=int(sel.sum()),intersite_sum=float(np.abs(pred[sel]-gt[sel]).sum()))
                for k,r in enumerate((view.fuel_distance,view.repair_distance),1):
                    values=pred[board.types==k,0]
                    if r is not None and len(values) and values.min()<1e4:
                        state.update(sensors=1,sensor_sum=float(abs(values.min()-r)))
        for mode,state in report.items():
            totals[mode].update(state)
            append(out/(tag+"-maps.jsonl"),dict(index=i,mode=mode,**state))
    result={}
    for mode,c in totals.items():
        result[mode]=dict(**c,accuracy=c["hits"]/max(1,c["firsts"]),mae=c["mae_sum"]/max(1,c["pairs"]),
                          intersite_mae=c["intersite_sum"]/max(1,c["intersite_pairs"]),
                          sensor_mae=c["sensor_sum"]/max(1,c["sensors"]))
    write(out/(tag+".json"),result)
    return result


def maths(out):
    board=Board((".....",),4);targets=np.array([0]);pos=np.array([0,2])
    weights=torch.as_tensor(np.minimum(board.start,board.end)*.03+.2,dtype=torch.float64)
    weights.requires_grad_()
    active,raw=active_lengths(board,weights,targets,pos)
    assert np.allclose(active.detach().numpy(),raw)
    active.sum().backward()
    # A true symmetric edge has a common parameter in both directed copies.
    direction=np.array([s in (1,2) and t in (1,2) for s,t in zip(board.start,board.end)],float)
    weights2=torch.tensor(np.full(len(board.start),.2),dtype=torch.float64,requires_grad=True)
    value,_=active_lengths(board,weights2,targets,pos);value.sum().backward()
    eps=1e-5
    def length(x):return float(dijkstra(board.graph(x),indices=[4])[0,pos].sum())
    fd=(length(.2+eps*direction)-length(.2-eps*direction))/(2*eps)
    assert abs(float(weights2.grad@torch.from_numpy(direction))-fd)<1e-7
    m=initial();env=Environment(Level.parse("cal\n100 100\nA....F...R.B"))
    v=BlindView.observe(env.view);b=Board(v.memory,11)
    penalty=b.penalties(m.cost).detach().numpy()
    assert np.array_equal(penalty,b.penalty)
    true=(v.fuel_distance,v.repair_distance)
    orig,_=b.field(penalty,0,true,False);cal,scale=b.field(penalty,0,true,True)
    residual=lambda field:sum(abs(field[b.types==k,0].min()-d) for k,d in enumerate(true,1))
    assert 0<residual(cal)<residual(orig) and np.any(scale)
    incompatible,sc=b.field(penalty,0,(3,15),True)
    assert abs(incompatible[b.types==1,0].min()-3)>0 and abs(incompatible[b.types==2,0].min()-15)>0
    for target,idx in enumerate(b.sites):
        finite=orig[target]<1e4
        assert np.allclose(orig[target,finite],dijkstra(b.graph(penalty),indices=idx)[finite])
    assert (b.graph(penalty)-b.graph(penalty).T).nnz==0
    no=Board(("...B",),3);_,s=no.field(no.penalty,0,(None,None),True);assert np.all(s==0)
    diag=Board((".#","#B"),3);assert not np.any((diag.start==0)&(diag.end==3))
    assert correct_steps(np.array([[0,1],[2,1],[1e4,1e4]]),np.array([[0,1],[2,1],[np.inf,np.inf]]),1)==(1,1,0)
    assert correct_steps(np.array([[2,1,1]]),np.array([[2,1,1]]),2)==(1,1,1)
    # Use a real pair with constant memory and different sensor values. A later fresh actor must agree.
    for _ in range(3):env.step(MOVES[1])
    env.step(MOVES[3]);a=BlindView.observe(env.view)
    env.step(MOVES[1]);bview=BlindView.observe(env.view)
    assert a.memory==bview.memory and a.fuel_distance!=bview.fuel_distance
    encoder=Encoder(m,"calibrated")
    for view in (a,bview,a):
        actual=encoder.encode(view);fresh=Encoder(m,"calibrated").encode(view)
        assert all(np.array_equal(k,j) for k,j in zip(actual,fresh))
    write(out/"result.json",dict(finite_difference=fd,calibration_before=residual(orig),calibration_after=residual(cal),
                                 inconsistent_fit_scales=sc.tolist(),
                                 scales=scale.tolist(),equal_memory=True,true_readings=true))


def train(m,data,split,out,pilot):
    m.cost.cuda()
    opt=torch.optim.Adam(m.cost.parameters(),lr=.001)
    rng=np.random.default_rng(59002);start=1
    if not pilot:
        state=torch.load(RUN/"M01p/resume.pt",weights_only=True,map_location="cpu")
        m.cost.load_state_dict(state["cost"]);opt.load_state_dict(state["opt"])
        rng.bit_generator.state=state["rng"];start=state["u"]+1
    for u in range(start,4 if pilot else 2401):
        opt.zero_grad();value=0.;control=None
        before=[v.detach().clone() for v in m.cost.parameters()] if pilot else []
        for i in rng.choice(split["fit"],4,replace=False):
            i=int(i);t=int(rng.integers(data.index[i]["samples"]))
            view=data.view(i,t);x,y=view.position;w=len(view.memory[0])
            board=Board(view.memory,(y+view.dy)*w+x+view.dx)
            sites,truth=data.truth(i)
            if not np.array_equal(sites,board.sites):raise ValueError("wrong true targets")
            targets=fit_targets(board,truth,y*w+x,rng)
            penalty=board.penalties(m.cost);loss,raw=objective(board,view,penalty,targets,truth)
            (loss/4).backward();value+=float(loss.detach())/4
            if pilot and (control is None or raw.size>control[-1].size):control=(board,view,targets,truth,raw)
        grad=float(torch.nn.utils.clip_grad_norm_(m.cost.parameters(),1.));opt.step()
        record=dict(update=u,loss=value,gradient=grad)
        if pilot:
            with torch.no_grad():
                b,v,target,truth,old=control
                new=objective(b,v,b.penalties(m.cost),target,truth)[1]
                finite=np.isfinite(old)&np.isfinite(new)
                record.update(weights=max(float((p-q).abs().max()) for p,q in zip(m.cost.parameters(),before)),
                              path_lengths=float(np.max(np.abs(old[finite]-new[finite]),initial=0)),
                              gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_reserved())
        append(out/"updates.jsonl",record)
        if not pilot and u%600==0:
            torch.save(m.cost.state_dict(),out/f"cost-{u:04}.pt")
            metrics(m,data,split["tune"],["learned"],out,f"tune-{u:04}")
    if pilot and not any(min(s["weights"],s["path_lengths"])>0 for s in read(out/"updates.jsonl")):raise ValueError("pilot")
    torch.save(dict(cost=m.cost.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,u=u),out/"resume.pt")
    if not pilot:
        order=[]
        for u in (600,1200,1800,2400):
            v=json.loads((out/f"tune-{u:04}.json").read_text())["learned"];order.append((v["accuracy"],-v["mae"],-u))
        best=-max(order)[2];path=out/f"cost-{best:04}.pt"
        (out/"frozen.pt").write_bytes(path.read_bytes());write(out/"selection.json",dict(update=best,sha=sha(path)))


def main():
    p=argparse.ArgumentParser();p.add_argument("tag",choices=("M-LOCK","M-MATH","M00z","M01p","M01t","M02"))
    tag=p.parse_args().tag;out=output(tag);torch.set_num_threads(1)
    if tag=="M-LOCK":lock(out);return
    if tag=="M-MATH":maths(out);return
    m=initial();data=Samples();split=load_split()
    if tag=="M00z":metrics(m,data,split["held"],["initial","learned"],out,"zero",zero=True)
    if tag in ("M01p","M01t"):train(m,data,split,out,tag=="M01p")
    if tag=="M02":
        m.cost.load_state_dict(torch.load(RUN/"M01t/frozen.pt",weights_only=True,map_location="cpu"))
        metrics(m,data,split["held"],["initial","learned","calibrated","half-calibrated"],out,"held")


if __name__=="__main__":main()
