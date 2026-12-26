"""Report coverage of all label configurations, including parity-related reversals if seen."""
from collections import Counter
import numpy as np
from banks_delay import HERE,save,DELAYS
def main():
    out={}
    for group,paths in [('fresh16000',sorted((HERE/'data').glob('train*.npz'))),('new800',sorted((HERE/'data').glob('valid*.npz'))),('logged1599',sorted((HERE/'data').glob('w9*.npz')))]:
        sc=Counter();post=[0]*11;witness=[]
        for f in paths:
            with np.load(f) as d:
                y=d['y'];m=d['m'];leg=((m[:,9,None]>>np.arange(8))&1).astype(bool);bits=((y[:,:,None]>>np.arange(11))&1).astype(bool);rev=np.diff(bits.astype(np.int8),axis=2)>0;mx=y.max(1);mn=np.where(leg,y,65535).min(1);sc['geometries']+=len(d['geometry']);sc['states']+=len(y);sc['legal_actions']+=int(leg.sum());sc['early_wide']+=int(((m[:,10]+m[:,11]==0)&(m[:,2]-m[:,4]>8)).sum());sc['after_service']+=int(((m[:,10]+m[:,11])>0).sum());sc['different_curves']+=int((mx!=mn).sum());sc['nonmonotonic_actions']+=int(rev.any(2).sum());sc['nonmonotonic_pairs']+=int(rev.sum())
                for j in range(11):post[j]+=int(bits[:,:,j].sum())
                if len(witness)<12:
                    for r,a,j in np.argwhere(rev)[:12-len(witness)]:witness.append(dict(geometry=d['geometry'][d['geo'][r]].decode(),step=int(m[r,0]),action_canonical=int(a),k_from=DELAYS[j],k_to=DELAYS[j+1],bits=int(y[r,a])))
        out[group]=dict(**sc,positive_per_delay=post,counterexamples_to_monotonicity=witness)
    save(HERE/'label-coverage.json',out)
if __name__=='__main__':main()
