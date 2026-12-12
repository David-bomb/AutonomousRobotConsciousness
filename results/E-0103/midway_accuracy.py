"""Совпадение команд после обучения первым ходам, при одинаковой учебной ориентации."""
from pathlib import Path
import numpy as np
import torch

from protocol import HERE,course,digest,read
from early_family39 import LEADER
from midway_training import OUT as RUN,ARMS,STEPS,BANK
from midway_reset import OUT as MEASURED
from train_policy_drift import network
from repeated_ride_training import PackedGrids

OUT=HERE/"midway-accuracy"


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    pairs=read(BANK/"data.json")
    trials=read(MEASURED/"result.json")
    assert read(RUN/"registration.json")["bank"]==digest(BANK/"data.json")
    assert read(BANK/"registration.json")["pairs"]==digest(MEASURED/"result.json")
    course.register(OUT/"registration.json",dict(code=digest(Path(__file__)),registration=digest(RUN/"registration.json"),
        design="At each pair in original orientation compare the two cut states with successful reference. Count "
               "matched actions, gains and losses versus online39 and subset lost on restarting. Frozen CPU only."))
    original={}
    for fn,sha in trials["files"].items():
        f=MEASURED/"groups"/fn
        assert digest(f)==sha
        original.update(read(f))
    cols={k:[]for k in ("packed_grid","geometry","local","action")}
    for shard in pairs["shards"]:
        f=BANK/"shards"/shard["file"]
        assert digest(f)==shard["sha"]
        with np.load(f,allow_pickle=False) as t:
            for k in cols:
                x=t[k]
                cols[k].append(x.reshape(-1,40,*x.shape[1:])[:,:2])
    z={k:np.concatenate(v) for k,v in cols.items()}
    y=z["action"]
    assert y.shape==(1230,2) and (y[:,0]==y[:,1]).all()
    g=PackedGrids(z["packed_grid"].reshape(-1,64,32))[:]
    inputs=torch.from_numpy(g),torch.from_numpy(z["geometry"].reshape(-1,6)).long(),torch.from_numpy(z["local"].reshape(-1,83))
    lost=[]
    ref=[]
    bands=np.array([p["band"]for p in pairs["pairs"]])
    for i,p in enumerate(pairs["pairs"]):
        src=original[p["task"]][p["band"]]
        lost.append(bool(src["continue"]["success"]and not src["reset"]["success"]))
        ref.append([int(src["continue"]["commands"][p["t"]]),int(src["reset"]["commands"][0])])
        assert src["action"]==y[i,0]
    lost=np.array(lost)
    ref=np.array(ref)
    agree=ref==y
    folders={"source":LEADER}
    for step in STEPS:
        for a in ARMS:
            folders[f"{a}-{step}"]=RUN/a/"models/warm"/str(step)
    sums={}
    for name,d in folders.items():
        if (HERE/"verified-target.json").exists():return
        if not (d/"summary.json").exists():continue
        output=OUT/(name+".json")
        w=d/"weights.pt"
        assert digest(w)==read(d/"summary.json")["weights"]
        if not output.exists():
            net=network(w)
            vals=torch.cat([net(*(x[i:i+32]for x in inputs)) for i in range(0,len(g),32)])
            acts=vals.argmax(1).numpy().reshape(y.shape)
            if name=="source":assert np.array_equal(acts,ref)
            scores={}
            for band in ("short","long"):
                b=bands==band
                scores[band]={}
                assert b.sum()==trials["profiles"][band]["pair"]
                assert (b&lost).sum()==trials["profiles"][band]["lost"]
                for j,ctx in enumerate(("continue","reset")):
                    ok=acts[:,j]==y[:,j]
                    scores[band][ctx]=dict(matches=int((b&ok).sum()),n=int(b.sum()),
                        restored=int((b&lost&ok).sum()),lost_n=int((b&lost).sum()),
                        gains=int((b&ok&~agree[:,j]).sum()),losses=int((b&~ok&agree[:,j]).sum()))
            course.register(output,dict(weights=digest(w),actions=acts.tolist(),scores=scores))
        result=read(output)
        assert result["weights"]==digest(w)
        sums[name]=result["scores"]
        print(name,[(a["continue"]["matches"],a["reset"]["matches"],a["reset"]["restored"])for a in result["scores"].values()],flush=True)
    if len(sums)==len(folders):
        course.register(OUT/"result.json",dict(registration=digest(OUT/"registration.json"),scores=sums))


if __name__=="__main__":main()
