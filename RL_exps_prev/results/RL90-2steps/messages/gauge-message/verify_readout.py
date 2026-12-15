"""Numerical parity of PyTorch training readouts and NumPy deployment on every held-out source state."""
from common import HERE,read,write,restore
from graph import args,masses,signals
from features import public_features
from controller import Controller,probabilities
from collections import Counter
import numpy as np

def main():
    record=read(HERE/"examples.json")["records"];source=np.load(HERE/"direction-test.npz")
    meta=source["meta"];ctrl=Controller();families=("connected","disconnected","uniform")
    maxerr=dict.fromkeys(families,0.);tops=Counter();checks=Counter();data={}
    stored={k:source[k] for k in families}
    for i,row in enumerate(meta):
        map_id,_,_,t=map(int,row[:4])
        if map_id not in data:
            r=read(HERE/"observations"/(record[map_id][0]+".json"));assert r["split"]=="test"
            data[map_id]={int(z[0]):z for z in r["samples"]}
        _,snap,previous,y=data[map_id][t];v=restore(snap);pub=public_features(v,previous);params=args(v,previous)
        mask=np.array(y)!=-9
        for family in families:
            edge=(np.zeros((2,8,5),np.float32) if family=="disconnected" else signals(masses(params,ctrl.theta if family=="connected" else np.zeros(7))))
            result=probabilities(ctrl.params,family,pub,edge);expect=stored[family][i]
            err=float(np.max(np.abs(result-expect)));assert err<1e-5,(map_id,t,family,err)
            maxerr[family]=max(maxerr[family],err)
            for a,b,m in zip(result,expect,mask):
                ua=np.where(m,a[:,2]-.05*a[:,0],-99);ub=np.where(m,b[:,2]-.05*b[:,0],-99)
                if ua.argmax()!=ub.argmax():assert abs(ua.max()-ua[ub.argmax()])<1e-5;tops[family]+=1
                checks[family]+=1
    write(HERE/"readout-audit.json",dict(states=len(meta),geometries=len(data),per_model_rank_checks=checks,
          maximum_absolute_probability_error=maxerr,floating_point_tie_changes=tops))
    print("torch/numpy",maxerr,checks,tops,flush=True)
if __name__=="__main__":main()
