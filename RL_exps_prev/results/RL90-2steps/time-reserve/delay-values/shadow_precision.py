"""Independent W9 frame screen. Intervention precision is measured with real physical continuation labels."""
import numpy as np
from banks_delay import HERE,save
from train_delay import loadset
from train_pair import embeddings
from value_model import torch
def main():
    torch.set_num_threads(1);tab,n=loadset(sorted((HERE/'encoded').glob('w9-*.npz'))[15:]);m=tab['m'];y=tab['y']&1;ix=np.arange(len(y));base=m[:,8];legal=tab['a'][:,:,0]>100;out={}
    for arm in ('zero','dense'):
        p=[1/(1+np.exp(-x.astype(float).clip(-35,35))) for x in embeddings(tab,'cuda' if torch.cuda.is_available() else 'cpu',arm)];first=p[0][:,:,0] if arm=='dense' else p[0].mean(2);second=p[1][:,:,0] if arm=='dense' else p[1].mean(2);g=np.minimum(first-first[ix,base,None],second-second[ix,base,None]);a=np.where(legal,g,-3).argmax(1);bmax=np.maximum(first[ix,base],second[ix,base]);amin=np.minimum(first[ix,a],second[ix,a]);dy=y[ix,a].astype(int)-y[ix,base].astype(int);rows={}
        for group,sel in [('all',np.ones(len(y),bool)),('before-f-observed-by-evaluator',m[:,10]==0),('early-wide',(m[:,10]+m[:,11]==0)&(m[:,2]-m[:,4]>8)),('after-service',m[:,10]+m[:,11]>0)]:
            trials=[]
            for b_hi,a_lo in ((.75,.60),(.55,.75),(.38,.82),(.25,.85),(.16,.90),(.08,.95)):
                ch=sel&(a!=base)&(bmax<=b_hi)&(amin>=a_lo);trials.append(dict(base_ceiling=b_hi,alt_floor=a_lo,changes=int(ch.sum()),rescues=int((ch&(dy>0)).sum()),kills=int((ch&(dy<0)).sum()),ties=int((ch&(dy==0)).sum())))
            rows[group]=trials
        out[arm]=rows
    save(HERE/'held-shadow-precision.json',dict(geometries=n,frames=len(m),data=out))
if __name__=='__main__':main()
