"""Check that changing all long endpoint labels leaves every short-horizon gradient bit-identical."""
from hashlib import sha256
import numpy as np
import torch
from seq_banks import HERE,put
from seq_fit import dataset,tensors,loss,SequenceNet,SEEDS,STEPS
def main():
    torch.set_num_threads(1);data=dataset("fit");ph=data["phase"];valid=data["m"]
    masked=(ph[:,None]!=0)&valid
    assert np.all(data["y"][:,:,0,0][masked]==-1)
    idx=np.concatenate([np.flatnonzero(ph==s)[:32] for s in (0,1,2)]);batch=tensors(data,idx,"cpu")
    altered=[v.clone() for v in batch];r=altered[2][:,:,1];r[:,:,0]=2;r[:,:,1]=0;r[:,:,2]=2;r[:,:,3:7]=1;r[:,:,7]=4;r[:,:,8]=1
    torch.manual_seed(SEEDS[0]);model=SequenceNet(data["x"].shape[2]).eval()
    def grad(b,h):
        model.zero_grad(set_to_none=True);v=loss(model,b,h);v.backward();g=torch.cat([p.grad.reshape(-1) for p in model.parameters()]).numpy()
        return float(v.detach()),sha256(g.tobytes()).hexdigest()
    short1=grad(batch,"short");short2=grad(altered,"short");long1=grad(batch,"long");long2=grad(altered,"long")
    assert short1==short2 and long1!=long2
    sampling={}
    for seed in SEEDS:
        signatures=[]
        for horizon in ("short","long"):
            rng=np.random.default_rng(seed);dig=sha256()
            for _ in range(STEPS):dig.update(rng.choice(len(ph),128,p=data["p"]).astype("<i8").tobytes())
            signatures.append(dig.hexdigest())
        assert signatures[0]==signatures[1];sampling[str(seed)]=signatures[0]
    put(HERE/"mask-invariance.json",dict(batch=len(idx),post_first_legal_rows_censored=int(masked.sum()),short_original=short1,short_changed_long_labels=short2,
        long_original=long1,long_changed_long_labels=long2,identical_sampler_sha256=sampling,updates_each=STEPS))
    print("censored",int(masked.sum()),"matched",short1,flush=True)
if __name__=="__main__":main()
