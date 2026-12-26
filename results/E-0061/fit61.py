import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
from actor61 import Actor,F,torch,np
from common61 import HERE,RUNS,begin,read,sha,write,save_weights,record,setup
from examples61 import Examples,arrhash


def tensors(*xs):return [torch.as_tensor(x,device="cuda") for x in xs]


def objective(net,data,indices,public_idx,flip):
    q,legal,a,flip=tensors(data.q[indices],data.legal[data.state[indices]],data.pair_actions[indices],flip)
    a=a.long();flip=flip.long();row=torch.arange(len(a),device="cuda")
    logits=net.scores(q)
    pos,neg=logits[row,flip],logits[row,1-flip]
    paired=F.softplus(neg[row,a]-pos[row,a]).mean()
    action_loss=F.cross_entropy(pos.masked_fill(~legal,-1e4),a)
    args=tensors(*data.public_arrays(public_idx))
    phys,sites=net(*args)
    moves,target=tensors(data.actions[public_idx],data.follow[public_idx])
    loss_phys=F.nll_loss(phys,moves.long())
    loss_site=F.cross_entropy(sites,target.long())
    vals=torch.stack([paired,action_loss,loss_phys,loss_site])
    return paired+.5*action_loss+loss_phys+loss_site,vals,phys


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["H02p","H02t"])
    phase=parser.parse_args().phase
    out=begin(phase,{HERE/"fit61.py",HERE/"common61.py",HERE/"examples61.py"})
    setup();torch.cuda.set_per_process_memory_fraction(min(1.,750*1024**2/torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.reset_peak_memory_stats()
    data=Examples("fit")
    seal=read(RUNS/"H01-seal/result.json")
    assert seal["train"]==data.seal() and sha(RUNS/"H01-seal/plan.npz")==seal["plan_sha256"]
    with np.load(RUNS/"H01-seal/plan.npz") as packed:
        pairs,public,flip=[packed[k] for k in ("pairs","public","flip")]
    assert np.array_equal(flip,data.flip)
    pilot=phase=="H02p"
    if not pilot:assert read(RUNS/"H02p/result.json")["ok"]
    info={}
    for arm in "AB":
        torch.manual_seed(61003)
        net=Actor().cuda()
        net.load_state_dict(torch.load(RUNS/"H00/initial.pt",map_location="cuda",weights_only=True))
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        flips=data.flip if arm=="B" else np.zeros_like(data.flip)
        for i,(pair,pub) in enumerate(zip(pairs,public),1):
            loss,values,physical=objective(net,data,pair,pub,flips[pair])
            if not torch.isfinite(loss):raise ValueError("Nonfinite supervised loss")
            if pilot:
                prior={k:v.detach().clone() for k,v in net.named_parameters()}
                p0=physical.detach().exp()
            opt.zero_grad();loss.backward()
            grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True));opt.step()
            if i%100==0 or pilot:
                record(out/f"{arm}-updates.jsonl",dict(update=i,loss=values.detach().tolist(),gradient=grad,
                       pairs=arrhash(pair),public=arrhash(pub),peak=torch.cuda.max_memory_reserved()))
            if pilot:
                with torch.no_grad():p1=objective(net,data,pair,pub,flips[pair])[2].exp()
                delta={g:max(float((v-prior[k]).abs().max()) for k,v in net.named_parameters() if k.startswith(g))
                       for g in ("reach","priority")}
                physical=float((p1-p0).abs().max())
                assert grad>0 and min(delta.values())>0 and physical>0
                info[arm]=dict(gradient=grad,parameters=delta,physical=physical,peak_reserved=torch.cuda.max_memory_reserved())
                save_weights(net,out/f"{arm}-pilot.pt")
                break
            if i%800==0:
                save_weights(net,out/f"{arm}-{i}.pt")
                print(phase,arm,i,float(loss.detach()),flush=True)
        if not pilot:info[arm]=dict(final=sha(out/f"{arm}-2400.pt"),updates=2400)
    write(out/"result.json",dict(ok=True,arms=info,gpu=torch.cuda.get_device_name(),plan=seal["batches"]))


if __name__=="__main__":main()
