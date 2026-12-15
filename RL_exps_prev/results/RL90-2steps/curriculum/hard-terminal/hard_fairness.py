"""Reconstruct exposure by phase, compare hard-order multisets and independently refit two initial seeds."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import hard_fit as T
from hard_banks import HERE,put,sha
import numpy as np
import torch
def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    fit=json.loads((HERE/'fit.json').read_bytes());fr=json.loads((HERE/'freeze.json').read_bytes());budget=json.loads((HERE/'physical-budget-v2.json').read_bytes())
    data=T.load_data(['fit','student','extension'],explicit={'extension':budget['extension_shards']});val=T.load_data(['val'],explicit={'val':budget['validation_shards']})
    assert not data['ids']&val['ids'];models={};checks={}
    for seed in T.SEEDS:
        arrays={}
        for arm in T.MODES:
            rec=fit['models'][f'{arm}/{seed}'];arr=np.load(HERE/rec['indices'])['indices'];arrays[arm]=arr
            assert arr.shape==(1000,40) and np.array_equal(arr,T.schedule(data,seed,arm,1000))
            tier=data['tier'][arr];phases=[[int((seg==k).sum()) for k in range(4)] for seg in np.array_split(tier,4)];assert phases==rec['phases']
            target=[10000]*4 if arm=='uniform' else [4000,4000,12000,20000];assert np.array(phases).sum(0).tolist()==target
            models[f'{arm}/{seed}']=dict(updates=len(arr),examples=arr.size,phases=phases,geometry_forks_seen=len(np.unique(arr)),order=rec['schedule'],multiset=rec['multiset'])
        assert np.array_equal(np.sort(arrays['hard-mix'].ravel()),np.sort(arrays['curriculum'].ravel()))
        assert not np.array_equal(arrays['hard-mix'],arrays['curriculum'])
    xx=data['X'][data['mask']].astype(np.float32);norm=(xx.mean(0),xx.std(0).clip(.05));del xx
    with TemporaryDirectory(dir=HERE) as temp:
        T.HERE=Path(temp)
        for seed in T.SEEDS:
            arm=fr['primary'];r=T.train(seed,arm,data,val,norm,1000)
            a=torch.load(HERE/fit['models'][f'{arm}/{seed}']['file'],map_location='cpu',weights_only=True)
            b=torch.load(T.HERE/r['file'],map_location='cpu',weights_only=True)
            assert a['width']==b['width'] and a['gate']==b['gate'] and len(a['states'])==len(b['states'])==1
            original=a['states'][0];repeat=b['states'][0]
            assert set(original)==set(repeat) and all(torch.equal(v,repeat[k]) for k,v in original.items())
            checks[str(seed)]=dict(regime=arm,tensors=len(original),values=sum(v.numel() for v in original.values()),identical=True)
        T.HERE=HERE
    put(HERE/'fairness-and-refit.json',dict(schedules=models,refit=checks,matched_order_multisets=True,fit_geometry=len(data['ids']),validation_geometry=len(val['ids'])))
if __name__=='__main__':main()
