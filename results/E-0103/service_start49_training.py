"""Проверка всех исходов первой команды двух подготовок фазы 170."""
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from protocol import HERE,digest,read
from service_start49 import ROOT,TAGS,N,FOLDER
from rotation_probe import transformed

def source(tag):
    assert tag in TAGS
    return HERE/"drop48"/tag/"0"

def load(tag):
    folder=ROOT/tag
    init=source(tag)
    rec=read(folder/"result.json")
    reg=read(folder/"registration.json")
    assert rec["registration"]==digest(folder/"registration.json")
    assert reg["actor"]==read(init/"dev-native-cpu-replay.json")["weights"]==digest(init/"weights.pt")
    assert reg["code"]==digest(HERE/"service_start49.py") and reg["train"]==digest(FOLDER/"train.json")
    assert reg["rotate"]==digest(HERE/"rotation_probe.py")and reg["verify"]==digest(HERE/"service_orbit46.py")
    assert reg["source"]==digest(init/"config.json")and reg["choice"]==digest(HERE/"drop48/registration.json")
    rows=read(FOLDER/"train.json")["native"]
    assert len(rows)==len(set(row["task_id"]for row in rows))==960 and all("train"in row["name"]for row in rows)
    assert len(rec["files"])==2*960//N
    batches=[]
    for i in range(0,len(rows),N):
        path=folder/f"{i:04d}.json.gz"
        archive=folder/f"{i:04d}.json.npz"
        for f in (path,archive):assert rec["files"][f.name]==digest(f)
        bundle=json.loads(gzip.decompress(path.read_bytes()))
        expected=[transformed(row,g,False)if g else row for row in rows[i:i+N]for g in range(4)]
        assert len(bundle)==len(expected)==N*4
        with np.load(archive,allow_pickle=False) as data:
            head,q,values=[torch.from_numpy(data[k])for k in ("head","q","r")]
        assert head.shape==(4*N,627) and q.shape==values.shape==(4*N,8)and (head[:,623]==1).all()
        assert torch.isfinite(head).all() and torch.isfinite(q).all()
        selected=q.argmax(1)
        assert selected.tolist()==[s["greedy"]for s in bundle]
        for j,(row,element) in enumerate(zip(expected,bundle,strict=True)):
            rides=element["rides"]
            assert len(rides)==8
            for k,t in enumerate(rides):
                assert t["name"]==row["name"] and t["commands"][0]==str(k)and t["steps"]==len(t["commands"])
                assert (t["actual_return"]>=.85 if t["success"]else t["actual_return"]==0.)
        rewards=torch.tensor([[t["actual_return"]for t in s["rides"]]for s in bundle],dtype=torch.float32)
        assert torch.equal(rewards,values)
        batches.append(dict(head=head,q=q,rewards=values,action=selected))
    out={k:torch.cat([b[k]for b in batches])for k in batches[0]}
    for g,c in enumerate(rec["counts"]):
        idx=torch.arange(g,3840,4)
        a=out["action"][idx]
        good=out["rewards"]>0
        assert int(good[idx,a].sum())==c["greedy"]
        assert int(good[idx].any(1).sum())==c["solvable"] and int(good[idx].sum())==c["wins"]
        assert c["maps"]==960 and c["trials"]==7680
    return out

if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    for tag in sys.argv[1:]:
        data=load(tag)
        print(tag,{k:list(y.shape)for k,y in data.items()},read(ROOT/tag/"result.json")["counts"])
