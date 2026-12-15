"""P00-sanity uses constructed inputs and no environment rollouts."""
import copy
from common import GAMMA,HERE,LIMIT,RUNS,BlindView,Encoder,initial,np,save,single,tensors,torch
from ppo import Critic,gae,minibatch,pack


def main():
    out=RUNS/"P00-sanity"
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(1.,LIMIT/torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32=False
    encoder=Encoder()
    enc=[]
    for memory,dist in [(("#######","#F...F#","#.....#","#.....#","#######"),3),
                        (("#####","#...#","#...#","#####"),None)]:
        x,y=(3,2) if dist else (2,1)
        window=tuple(row[x-1:x+2] for row in memory[y-1:y+2])
        v=BlindView(memory,window,(x,y),1,0,dist,None,None,None)
        enc.append(encoder.encode(v))
    # Force address choice to distinguish old/new route scoring on two equal-F candidates.
    x,p,ids,geom,legal,reveal=[z.copy() for z in enc[0]]
    x.fill(0); p.fill(-1.e4); ids.fill(0)
    p[1,1]=p[3,1]=0
    ids[1,1]=1; ids[3,1]=2
    x[1,1,0]=1; x[3,1,0]=-1
    enc[0]=(x,p,ids,geom,legal,reveal)
    packed=pack([[np.expand_dims(z,0) for z in entry] for entry in enc])
    model=initial().cuda().eval()
    with torch.no_grad():
        for par in model.planner.parameters():
            par.zero_()
        model.planner.adjust[0].weight[0,0]=1.
        current=[]
        differences=[]
        for sign in (1.,-1.):
            model.planner.adjust[2].weight[0,0]=sign
            batch=model(*tensors(packed,"cuda"))[0]
            one=torch.cat([model(*(t.cuda() for t in single(entry)))[0] for entry in enc])
            differences.append(float(((one/.85).softmax(-1)-(batch/.85).softmax(-1)).abs().max()))
            score=torch.as_tensor(p,device="cuda")+model.planner.adjust(torch.as_tensor(x,device="cuda")).squeeze(-1)
            a,k=np.unravel_index(int(score.argmax()),score.shape)
            current.append(int(ids[a,k]))
        before=model(*tensors(packed,"cuda"))[0].clone()
        critic=Critic().cuda()
        a=critic(torch.zeros(2,10,device="cuda"))
        b=critic(torch.ones(2,10,device="cuda"))
        after=model(*tensors(packed,"cuda"))[0]
        critic_effect=float((a-b).abs().max())
        actor_drift=float((after-before).abs().max())
        invalid=float((after/.85).softmax(-1).masked_select(~torch.as_tensor(packed[4],device="cuda")).sum())
    if current!=[1,2] or max(differences)>5e-5 or actor_drift or not critic_effect or invalid:
        raise ValueError(f"Synthetic boundary check: {current}, {differences}, {actor_drift}, {critic_effect}, {invalid}")
    errors={}
    for why in ("SUCCESS","EMPTY","BROKEN","LIMIT"):
        phi=np.asarray([-.42,-.19,-.25,0.])
        r=GAMMA*phi[1:]-phi[:-1];r[-1]+=why=="SUCCESS"
        disc=GAMMA**np.arange(3)
        errors[why]=abs(float(disc@r)+phi[0]-disc[-1]*(why=="SUCCESS"))
        adv,_=gae(r,np.array([.31,.17,.89]))
        assert abs(adv[-1]-(r[-1]-.89))<1e-8
    assert max(errors.values())<1.e-8 and (256*(512/256))/(64*(64/64))==8
    save(out/"summary.json",dict(addresses=current,batch_diff=differences,invalid_mass=invalid,
        critic_effect=critic_effect,actor_drift=actor_drift,terminal_errors=errors,long_to_short_weight=8.))


if __name__=="__main__":
    main()
