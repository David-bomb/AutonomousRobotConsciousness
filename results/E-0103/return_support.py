"""Покрытие действий в одинаковых штатных наблюдениях для обеих выборок возвратов."""
from collections import Counter
from hashlib import blake2b
from pathlib import Path
import numpy as np

from achieved_returns import OUT
from protocol import course, digest, read


def main():
    source=read(OUT/"data.json")
    masks=[{},{}]
    counts=[Counter(),Counter()]
    actions=[Counter(),Counter()]
    for i,shard in enumerate(source["shards"]):
        file=OUT/"shards"/f"{i:02}.npz"
        assert digest(file)==shard["data"]
        with np.load(file,allow_pickle=False) as data:
            arrays=[data[name] for name in ("grids","geometry","local","action","augmented","reward")]
        for grid,geom,local,action,augmented,reward in zip(*arrays,strict=True):
            token=blake2b(digest_size=16)
            for value in (grid,geom,local):
                token.update(value.tobytes())
            k=token.digest()
            j=int(augmented)
            masks[j][k]=masks[j].get(k,0)|(1<<int(action))
            counts[j]["states"]+=1
            counts[j]["positive"]+=int(reward>0.)
            actions[j][str(action)]+=1
    result={}
    for i,name in enumerate(("original","achieved")):
        coverage=Counter(mask.bit_count() for mask in masks[i].values())
        result[name]=dict(counts=counts[i],unique=len(masks[i]),distinct_actions=coverage,by_action=actions[i])
    course.register(OUT/"action-support.json",dict(data=digest(OUT/"data.json"),source=digest(Path(__file__)),arms=result))
    for name,r in result.items():
        print(name,r["counts"],r["unique"],dict(r["distinct_actions"]),flush=True)


if __name__=="__main__":
    main()
