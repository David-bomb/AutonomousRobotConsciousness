"""Обучение оценок парных физических продолжений с общей политикой после выбора."""
from sensor_train import *
from sensor_policy import RETRAINED
from sensor_council import CompareNet,geometric_fork,mission_evidence
from torch.nn import functional as F

def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',default='causal1');p.add_argument('--model',default='round2.pt');p.add_argument('--output',default='council.pt');p.add_argument('--seed',default=300424,type=int);p.add_argument('--steps',default=700,type=int);p.add_argument('--maps',default=800,type=int);p.add_argument('--geometry',action='store_true');p.add_argument('--mission',action='store_true');p.add_argument('--historical-unmasked',action='store_true');args=p.parse_args();torch.manual_seed(args.seed);torch.set_num_threads(2)
    folder=HERE/args.folder; mats={k:[] for k in ['x','legal','q','rewards','meta']};files=[]
    reg=json.loads((folder/'bank.json').read_bytes());assert file_hash(HERE/args.model)==reg['parent']
    bank={r['name']:r for r in rows('train')+rows('aux')} if args.geometry else {}
    for name,g in reg['maps'][:args.maps]:
        path=folder/(name+'.npz');
        with np.load(path) as a:
            assert str(a['geometry'])==g; files.append((path.name,file_hash(path)))
            if 'x' in a:
                for k in mats:
                    values=a[k]
                    if k=='x' and args.geometry:
                        cache=HERE/'fork_geometry';cache.mkdir(exist_ok=True); filename=cache/(name+'.npy')
                        if filename.exists(): geom=np.load(filename)
                        else:
                            env=Environment(student.level(bank[name]),health_period=2); prev=(None,None);geom=[];steps=set(a['meta'][:,0].tolist())
                            for step,command in enumerate(str(a['trace'])):
                                v=env.view
                                if step in steps:geom.append(geometric_fork(v,prev))
                                prev=v.fuel_distance,v.repair_distance;env.step(MOVES[int(command)])
                            geom=np.stack(geom).astype('f2');assert len(geom)==len(values)
                            np.save(filename,geom)
                        values=np.concatenate([values,geom],axis=2)
                        if args.mission:
                            cache=HERE/'fork_mission';cache.mkdir(exist_ok=True);filename=cache/(name+'.npy')
                            if filename.exists(): mission=np.load(filename)
                            else:
                                env=Environment(student.level(bank[name]),health_period=2);prev=(None,None);mission=[];steps=set(a['meta'][:,0].tolist())
                                for step,command in enumerate(str(a['trace'])):
                                    v=env.view
                                    if step in steps:mission.append(mission_evidence(v,prev))
                                    prev=v.fuel_distance,v.repair_distance;env.step(MOVES[int(command)])
                                mission=np.stack(mission).astype('f2');np.save(filename,mission)
                            values=np.concatenate([values,mission],axis=2)
                    mats[k].append(values)
    device='cuda' if torch.cuda.is_available() else 'cpu'; t={k:torch.from_numpy(np.concatenate(v)).to(device) for k,v in mats.items()};x=t['x'];legal=t['legal'];q=t['q'];r=t['rewards'][:,:,0]; known=(r>=0) if args.historical_unmasked else ((r>=0)&legal); win=(r>0)&known; good=(q<tutor.INF)&legal; best=good&(q==q.min(1,keepdim=True).values); both=(win.any(1)&((r==0).any(1))); danger=(good.any(1)&((~good)&known).any(1));groups=[torch.where(g)[0] for g in (both,danger,known.any(1))];assert all(len(g)>0 for g in groups)
    group_sizes=(32,24,72)
    exhaustive=bool(known[legal].all())
    batch_index=torch.arange(len(x),device=device)
    anchor_a=t['meta'][:,1].long();anchor_b=t['meta'][:,2].long()
    a_wins=win[batch_index,anchor_a];b_wins=win[batch_index,anchor_b]
    if exhaustive:
        alternative_only=(~a_wins)&(~b_wins)&win.any(1)
        masks=[a_wins!=b_wins,alternative_only,both,danger,known.any(1)]
        groups=[torch.where(g)[0] for g in masks if g.any()]
        group_sizes=[size for size,g in zip((30,14,28,20,36),masks) if g.any()]
    net=CompareNet(x.shape[-1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.020);log=[]
    for s in range(args.steps):
        ids=torch.cat([g[torch.randint(len(g),(n,),device=device)] for n,g in zip(group_sizes,groups)]);m=legal[ids];tested=known[ids];z=net(x[ids].float(),m);out=win[ids];vs=good[ids];be=best[ids];pairs=(out[:,:,None]&(tested&~out)[:,None,:]);diff=z[:,:,0,None]-z[:,None,:,0];pair_loss=F.softplus(.6-diff[pairs]).mean()
        loss=pair_loss+.45*F.binary_cross_entropy_with_logits(z[:,:,0][tested],out[tested].float())+.55*F.binary_cross_entropy_with_logits(z[:,:,1][m],vs[m].float())+.28*F.binary_cross_entropy_with_logits(z[:,:,2][m],be[m].float())
        if exhaustive:
            differing=a_wins[ids]!=b_wins[ids];loc=torch.arange(len(ids),device=device)
            contrast=z[loc,anchor_a[ids],0]-z[loc,anchor_b[ids],0]
            sign=(a_wins[ids].float()-b_wins[ids].float())
            if differing.any():
                loss=loss+.45*F.softplus(.6-sign[differing]*contrast[differing]).mean()
            reserves=t['rewards'][ids,:,3].float()/200
            loss=loss+.20*F.smooth_l1_loss(z[:,:,3][out].sigmoid(),reserves[out])
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.5);opt.step()
        if (s+1)%100==0:log.append(float(loss.detach()))
    target=HERE/args.output
    torch.save(dict(n=x.shape[-1],geometry=args.geometry,mission=args.mission,all_actions=bool(known[legal].all()),prior=torch.load(HERE/args.model,weights_only=True),a=torch.load(INCUMBENT,weights_only=True),b=torch.load(RETRAINED,weights_only=True),state=net.cpu().state_dict()),target)
    write(target.with_suffix('.json'),dict(files=files,seed=args.seed,steps=args.steps,geometry_count=len(files),states=len(x),paired_outcome_disagreements=int(both.sum()),unrecoverable_alternatives=int(danger.sum()),physical_alternatives=int((r>=0).sum()),legal_alternatives=int(((r>=0)&legal).sum()),counterfactual_wall_attempts=int(((r>=0)&~legal).sum()),historical_unmasked=args.historical_unmasked,loss=log,weights=file_hash(target))); print('fitted',len(files),len(x),int(both.sum()),file_hash(target),flush=True)
if __name__=='__main__':main()


