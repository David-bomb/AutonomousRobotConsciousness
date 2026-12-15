"""Direction diagnostics on geometries excluded from fitting the new experts."""
import argparse,json
from collections import defaultdict
from banks import HERE,SOURCE,FAMILIES,lines,save
from training import forward,torch,np,Experts

def main():
    a=argparse.ArgumentParser();a.add_argument('--hard',action='store_true');hard=a.parse_args().hard;prefix='hard-' if hard else ''
    from hard_model import HardExperts
    nets=[]
    for k in ('ordinary','family'):
        q=(HardExperts if hard else Experts)();q.load_state_dict(torch.load(HERE/(prefix+k+'.pt'),map_location='cpu',weights_only=True)['state']);nets.append(q.eval())
    sums=defaultdict(lambda:dict(n=0,top=np.zeros(3,np.int64),nll=np.zeros(3),parent=0,corrected=np.zeros(3,np.int64),spoiled=np.zeros(3,np.int64),route=0));conf=np.zeros((4,4),int);witness=[];wcount=defaultdict(int)
    source=lines(SOURCE);pick=lines(HERE/'pick-maps.jsonl');by_map=defaultdict(lambda:defaultdict(lambda:[0,0,0]));rng=np.random.default_rng(891132717)
    with torch.inference_mode():
        for f in sorted((HERE/'encoded').glob('*.npz')):
            with np.load(f) as z:
                ii=np.flatnonzero(z['valid']);
                if not len(ii):continue
                t={k:torch.from_numpy(z[k][ii]) for k in ('latent','prior','fields')};m=z['meta'][ii];y=z['y'][ii];fam=z['fam'][ii];tier=z['tier'][ii];idx=z['idx'][ii]
            pri=t['prior'].float().log_softmax(-1).numpy();parts=[[],[]];routes=[]
            for j in range(0,len(y),1000):
                sub=slice(j,j+1000)
                for k,net in enumerate(nets):
                    mix,_,gate=forward(net,t,sub);parts[k].append(mix.numpy())
                    if k:routes.extend(gate.argmax(1).numpy().tolist())
            pred=np.stack([pri,*[np.concatenate(v) for v in parts]],1);choose=np.where(y[:,None,:]!=3,pred[:,:,:,0],-1e6).argmax(2);correct=y[np.arange(len(y))[:,None],choose]==0
            legal=y!=3;yy=np.minimum(y,2);nll=-(np.take_along_axis(pred,yy[:,None,:,None],axis=3).squeeze(3)*legal[:,None,:]).sum(2)/legal.sum(1)[:,None]
            parent=m[:,8].clip(0,7);pc=y[np.arange(len(y)),parent]==0;rr=np.array(routes);crit=(m[:,2]>=m[:,4])&(m[:,2]-m[:,4]<=3);islog=m[:,14]>0;name='fresh-pick' if f.name.startswith('pick') else 'w9-validation' if f.name.startswith('logged') else 'walk-validation'
            masks={'all':np.ones(len(y),bool),'critical':crit,'critical-H4':crit&(tier==4),'critical-parent-wrong':crit&~pc,'critical-parent-right':crit&pc,'last-viable':m[:,13]==1,'success-control':m[:,14]==1,'critical-success-control':crit&(m[:,14]==1),'critical-failed':crit&(m[:,14]==2),'first-observation':m[:,0]==0,'early-eight':m[:,0]<8,'late-after-service':(m[:,10]+m[:,11])>0}
            for j,ff in enumerate(FAMILIES):masks['family-'+ff]=fam==j
            for label,mask in masks.items():
                if not mask.any():continue
                d=sums[name+'/'+label];d['n']+=int(mask.sum());d['top']+=correct[mask].sum(0);d['nll']+=nll[mask].sum(0);d['parent']+=int(pc[mask].sum());d['corrected']+=(correct[mask]&~pc[mask,None]).sum(0);d['spoiled']+=(~correct[mask]&pc[mask,None]).sum(0);d['route']+=int((rr[mask]==fam[mask]).sum())
                for geom in np.unique(idx[mask]):
                    mm=mask&(idx==geom);v=by_map[name+'/'+label][int(geom)];v[0]+=int(mm.sum());v[1]+=int(correct[mm,1].sum());v[2]+=int(correct[mm,2].sum())
            if name=='fresh-pick':np.add.at(conf,(fam,rr),1)
            for j in np.flatnonzero(crit&(correct[:,1]!=correct[:,2])):
                kind=(name,int(tier[j]),bool(correct[j,2]));
                if wcount[kind]>=5:continue
                wcount[kind]+=1;r=(pick if name=='fresh-pick' else source)[int(idx[j])];witness.append(dict(kind=name,geometry=r['geometry'],index=int(idx[j]),family=FAMILIES[fam[j]],tier=int(tier[j]),meta=m[j].tolist(),canonical_labels=y[j].tolist(),choices=choose[j].tolist(),descend_probability=np.exp(pred[j,:,:,0]).round(4).tolist()))
    for d in sums.values():
        for k in ('top','corrected','spoiled'):d[k]=d[k].tolist()
        d['nll']=(d['nll']/d['n']).round(6).tolist()
    for key,bucket in by_map.items():
        tab=np.asarray(list(bucket.values()));draw=tab[rng.integers(len(tab),size=(2000,len(tab)))].sum(1);diff=(draw[:,2]-draw[:,1])/draw[:,0]
        sums[key]['geometries']=len(tab);sums[key]['family_minus_ordinary_cluster_bootstrap_95']=np.quantile(diff,[.025,.975]).round(6).tolist()
    save(HERE/(prefix+'direction-results.json'),dict(models=['common-pretrain','ordinary','family'],labels=['descend','equal','ascend','illegal'],sets=dict(sums),fresh_router_confusion=conf.tolist(),router_order=FAMILIES));save(HERE/(prefix+'direction-witnesses.json'),witness)
    for k in ('w9-validation/last-viable','w9-validation/critical-H4','fresh-pick/all','fresh-pick/critical'):
        print(k,sums[k],flush=True)
if __name__=='__main__':main()
