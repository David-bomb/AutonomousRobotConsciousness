"""Check the frozen S05 policy under independent frame permutations on synthetic observations."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch

from check_s00 import BlindView, MOVES, HERE, BR, direction_table, expected, probabilities
from actor66 import Orbit, choose, load_policy, read_model


def main():
    selection=json.loads((BR/"runs/S04/selection.json").read_bytes())
    frozen=BR/"runs/S04/selected.pt"
    assert sha256(frozen.read_bytes()).hexdigest()==selection["weights"]
    net,width=read_model(frozen)
    assert width==8
    deployed=load_policy(frozen)
    orbit=Orbit(net)
    perm=direction_table()
    fixtures=[
        BlindView(("..B..","..#..",".....","..#..","....."),(".#.","...",".#."),(2,2),0,-2,None,None,None,None),
        BlindView(("F.B...","...#R.","..#..?"),("###","F.B","..."),(1,0),1,0,1,3,MOVES[0],False),
        BlindView((".....B.","..?..F.",".##....","R?..#.."),("..B","..F","..."),(4,1),1,-1,1,7,MOVES[0],True),
    ]
    gaps=[]
    pgaps=[]
    changed_ties=0
    singleton=0
    for v in fixtures:
        raw=orbit.combined(v,range(width))
        assert choose(raw)==MOVES.index(deployed(v))
        for g in range(8):
            w=expected(v,g,perm)
            z=orbit.combined(w,range(width))[perm[g]]
            gaps.append(float(np.max(np.abs(raw-z))))
            pgaps.append(float(np.max(np.abs(probabilities(raw)-probabilities(z)))))
            top=np.flatnonzero(raw==raw.max())
            assert np.array_equal(top,np.flatnonzero(z==z.max()))
            before=choose(raw)
            back=int(np.flatnonzero(perm[g]==MOVES.index(deployed(w)))[0])
            assert back in top and before in top
            if len(top)==1:
                assert before==back
                singleton+=1
            else:
                changed_ties+=before!=back
    assert max(gaps)<1e-5 and max(pgaps)<1e-5 and changed_ties>0 and singleton>0
    audit=dict(weights_sha256=selection["weights"],observations=len(fixtures),frames=len(gaps),
               singleton_comparisons=singleton,changed_greedy_ties=changed_ties,
               max_aligned_logit_delta=max(gaps),max_aligned_probability_delta=max(pgaps))
    with (HERE/"S05-equivariance.json").open("x",encoding="utf-8") as file:
        json.dump(audit,file,indent=2)
        file.write("\n")
    print(json.dumps(audit))


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
