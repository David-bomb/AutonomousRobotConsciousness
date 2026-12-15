"""Verify the complete paired input manifest and the map/frame sampling unit before CUDA fitting."""
from collections import Counter
import json
import numpy as np
from audit_lock import HERE,BR,read,rows,sha

def main():
    run=BR/"runs"
    folders=[run/"LR01p",*sorted(run.glob("LR01t-*"))]
    assert len(folders)==11
    split=read(run/"LR-LOCK/split.json")
    expected={i:k for k in ("fit","tune","held") for group in split[k].values() for i in group}
    assert len(expected)==1260
    done=set();counts=Counter();criteria=Counter()
    for folder in folders:
        assert read(folder/"result.json")["index"]==sha(folder/"index.jsonl")
        for r in rows(folder/"index.jsonl"):
            i,role=r["i"],r["role"]
            assert i not in done and expected[i]==role
            done.add(i)
            f=folder/r["data"];assert sha(f)==r["sha"] and sha(folder/r["trace"])==r["trace_sha"]
            with np.load(f) as z:
                valid_by_arm=[]
                for arm in ("W","L"):
                    p=z[arm+"_price"];slot=z[arm+"_slot"]
                    assert set(np.unique(p))<={-1,0,1,2}
                    site=(p>=0).any(1)
                    assert np.all((p==0).any(1)[site])
                    frame_ok=[bool(site[slot==j].any()) for j in range(4)]
                    valid_by_arm.append(any(frame_ok))
                    criteria[f"{role}_{arm}_empty_frames"]+=4-sum(frame_ok)
            counts[role]+=1;criteria[role+"_paired_usable_maps"]+=all(valid_by_arm)
    assert done==set(expected)
    result=dict(maps=dict(counts),availability=dict(criteria),all_file_hashes_match=True)
    with (HERE/"LR02-input-audit.json").open("x",encoding="utf-8") as file:json.dump(result,file,indent=2)
    print(json.dumps(result))
if __name__=="__main__":
    main()
