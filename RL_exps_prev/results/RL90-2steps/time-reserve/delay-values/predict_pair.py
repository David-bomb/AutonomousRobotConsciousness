"""Held W9 proposals, their true per-action alternatives, and calibration of the learned comparison."""
import argparse
import numpy as np
from banks_delay import HERE,save
from train_delay import loadset,get
from train_pair import embeddings
from pair_model import PairNet
from value_model import torch
def main():
    pp=argparse.ArgumentParser();pp.add_argument('size');args=pp.parse_args();prefix='pair'+args.size if args.size.isdigit() else args.size;torch.set_num_threads(1);dev='cuda' if torch.cuda.is_available() else 'cpu';tab,n=loadset(sorted((HERE/'encoded').glob('w9-*.npz'))[15:]);leg=tab['a'][:,:,0]>100;m=tab['m'];ids=np.arange(len(m));base=m[:,8];y=tab['y'];t=((y[:,:,None]>>np.arange(11))&1).astype(int);early=m[:,10]+m[:,11]==0;out={}
    for arm in ('zero','dense'):
        model=PairNet().to(dev).eval();model.load_state_dict(torch.load(HERE/f'{prefix}-{arm}.pt',weights_only=True,map_location='cpu')['state']);pres=embeddings(tab,dev,arm);allout=[]
        with torch.inference_mode():
            for i in range(0,len(m),512):
                idx=slice(i,i+512);x,_=get(tab,idx,dev);z=model(*x,*[torch.as_tensor(v[idx],device=dev) for v in pres],torch.as_tensor(base[idx].astype(np.int64),device=dev));allout.append(z.softmax(-1).cpu().numpy())
        z=np.concatenate(allout);z[ids,base]=0.;rows={}
        for title,sel in [('all',np.ones(len(m),bool)),('early-wide',early&(m[:,2]-m[:,4]>8)),('after-service',~early)]:
            arr={};maxk=t.max(1);vbase=t[ids,base];arr['sampled']=int(sel.sum());arr['recoverable_base_errors']=int((sel&((maxk[:,0]-vbase[:,0])>0)).sum())
            for k in (0,2,5,7):
                scalar=z[:,:,k,2]-1.3*z[:,:,k,0];a=np.where(leg,scalar,-3).argmax(1);diff=t[ids,a,k]-vbase[:,k];mx=maxk[:,k]-vbase[:,k]
                thresholds=[]
                for cut in (.10,.20,.35,.5,.7):
                    change=sel&(a!=base)&(scalar[ids,a]>=cut);thresholds.append(dict(threshold=cut,changes=int(change.sum()),gains=int((change&(diff>0)).sum()),losses=int((change&(diff<0)).sum()),equal=int((change&(diff==0)).sum())))
                arr[str(k)]=dict(possible_gains=int(((mx>0)&sel).sum()),thresholds=thresholds)
            rows[title]=arr
        out[arm]=rows
    save(HERE/f'pair-prediction-{args.size}.json',dict(held_geometries=n,models=out))
if __name__=='__main__':main()
