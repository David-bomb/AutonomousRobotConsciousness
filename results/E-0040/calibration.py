"""PH-CAL evaluates distributions and restores map clustering for uncertainty."""
import numpy as np
from run import DATA,entries,load,save,torch
from train import datasets


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    sample_idx=entries(DATA/"PH01-index.jsonl")
    models=[(name,load(f),ablate) for name,f,ablate in
            (("PH00","before.pt",False),("PH02","supervised.pt",False),("PH04","frozen.pt",False),("PH05","frozen.pt",True))]
    results={}
    for key,(features,labels,_) in datasets("diagnostic").items():
        src=[r for r in sample_idx if r["bank"]==key and r["group"]=="diagnostic"]
        keys,imap=np.unique([r["name"] for r in src],return_inverse=True)
        assert len(keys)==80 and len(imap)==len(labels)
        valid=labels.any(-1)
        excess=features[...,3].max(-1)>0
        tgt=labels/labels.sum(-1,keepdims=True).clip(min=1)
        prior=np.where(features[...,0]>.5,-features[...,4],-10000.).argmax(-1)
        base=np.take_along_axis(labels,prior[...,None],-1)[...,0]
        samples=np.random.default_rng(40009).integers(0,len(keys),(2000,len(keys)))
        results[key]={}
        for name,net,ablate in models:
            lp=np.concatenate([net.ranking(torch.from_numpy(features[i:i+256]),ablate=ablate).log_softmax(-1).numpy()
                               for i in range(0,len(features),256)])
            pr=np.exp(lp)
            act=pr.argmax(-1)
            hit=np.take_along_axis(labels,act[...,None],-1)[...,0]
            grouped={}
            for label,mask in (("all",valid),("excess",valid&excess)):
                gain=(hit.astype(int)-base)*mask
                num=np.bincount(imap,weights=gain.sum(1),minlength=len(keys))
                den=np.bincount(imap,weights=mask.sum(1),minlength=len(keys))
                boot=num[samples].sum(1)/den[samples].sum(1).clip(min=1)
                grouped[label]=dict(n=int(mask.sum()),hit=int(hit[mask].sum()),base=int(base[mask].sum()),
                    mean_hit_delta=float(num.sum()/den.sum()),delta_ci95=np.quantile(boot,[.025,.975]).tolist(),
                    cross_entropy=float((-(lp*tgt).sum(-1))[mask].mean()),
                    brier=float(((pr-tgt)**2).sum(-1)[mask].mean()))
            results[key][name]=grouped
    save("PH-CAL.json",results)


if __name__=="__main__":
    main()
