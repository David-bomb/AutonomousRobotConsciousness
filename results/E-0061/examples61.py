"""H01-seal/H02/H03 share the same ordered pair table and public labels."""
from collections import defaultdict
import hashlib
from pathlib import Path
import numpy as np
from common61 import RUNS, lines, read, sha, write, record


def arrhash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


class Examples:
    def __init__(self,role):
        folder=RUNS/"H01"
        assert sha(folder/"index.jsonl")==read(folder/"ready.json")["index"]
        rows=sorted((r for r in lines(folder/"index.jsonl") if r["role"]==role),key=lambda r:r["file"])
        self.rows=rows
        dp=defaultdict(list);act_offset=[0];total=0
        for ei,r in enumerate(rows):
            p=folder/r["file"];assert sha(p)==r["sha256"]
            with np.load(p) as z:
                count=len(z["actions"]);m=z["pairs"].copy()
                m[:,0]+=total
                for k in ("act","sites","bias","legal","follow","actions","q"):dp[k].append(z[k])
                dp["meta"].append(m)
                dp["ep"].append(np.full(len(m),ei,dtype=np.int32))
                act_offset.extend((z["offsets"][1:]+act_offset[-1]).tolist())
                total+=count
        for k,ls in dp.items():setattr(self,k,np.concatenate(ls))
        self.offset=np.asarray(act_offset,np.int64)
        self.successful=np.flatnonzero(self.follow>=0)
        self.state=self.meta[:,0]
        self.pair_actions=self.actions[self.state]
        self.flip=np.zeros(len(self.q),np.uint8)
        bins=defaultdict(list)
        for i,(ei,meta) in enumerate(zip(self.ep,self.meta)):
            bins[(rows[ei]["source"],int(meta[1]),int(meta[3]))].append(i)
        rng=np.random.default_rng(61002)
        self.groups={}
        for key in sorted(bins):
            ids=np.array(bins[key])
            changed=rng.permutation(ids)[:len(ids)//2]
            self.flip[changed]=1
            self.groups[str(key)]=[len(ids),len(changed)]
        assert len(self.offset)==len(self.actions)+1 and self.offset[-1]==len(self.act)
        assert np.all(self.legal[self.state,self.pair_actions]) and self.flip.any()
        assert np.all((self.follow<0)|(self.follow<np.diff(self.offset)))

    def public_arrays(self,idx):
        lengths=self.offset[idx+1]-self.offset[idx]
        positions=np.arange(lengths.max())[None,:]
        valid=positions<lengths[:,None]
        packed=self.offset[idx,None]+np.minimum(positions,lengths[:,None]-1)
        return self.act[packed],self.sites[packed],self.bias[packed],self.legal[idx],valid

    def seal(self):
        names=("q","meta","ep","actions","legal","act","sites","bias","follow","offset","flip")
        return {k:arrhash(getattr(self,k)) for k in names}


def schedule(data):
    rng=np.random.default_rng(61004)
    pair=rng.integers(len(data.q),size=(2400,128),dtype=np.int32)
    pub=rng.choice(data.successful,size=(2400,128)).astype(np.int32)
    return pair,pub


if __name__=="__main__":
    from common61 import begin,HERE
    out=begin("H01-seal",{HERE/"examples61.py",HERE/"common61.py",HERE/"prepare61.py"})
    data=Examples("fit")
    ix,state=schedule(data)
    np.savez_compressed(out/"plan.npz",pairs=ix,public=state,flip=data.flip)
    write(out/"result.json",dict(train=data.seal(),plan_sha256=sha(out/"plan.npz"),batches={"pairs":arrhash(ix),"public":arrhash(state)},
         strata=data.groups,pairs=len(data.q),states=len(data.actions),successful_states=len(data.successful),
         shared_fields=["pair id, view and both addresses","legal action","physical action, public site","batch index, public sample"],
         differs=["positive pair index","goal selected for conditional action CE"]))
