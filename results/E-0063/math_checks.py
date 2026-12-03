import numpy as np
from common import dump,start,model
from inference import compatible,previous_memories,posterior,reweight
from policy_impl import BlindView,MOVES,Policy


def main():
    out = start("IV-MATH",63001)
    m = ("F...?",".F..B",".....","..R..","?????")
    q,p = (1,1),(2,2)
    masks = previous_memories(m,p,q)
    assert m in masks and len(masks)==4
    for mask in masks:
        assert mask[1][1]=="F" and mask[3][2]=="R"
        assert all(mask[y][x]==m[y][x] for y in range(3) for x in range(3))
    goal_grid = ("....","...B","..RF","....")
    alternatives = previous_memories(goal_grid,(2,1),(1,1))
    assert any(g[1][3]=="?" for g in alternatives) and all(g[2][3]=="F" for g in alternatives)
    assert compatible(None,None)==(None,) and compatible(1,0)==(0,) and compatible(1,1)==(1,2)
    # From (1,0) to (2,0), nearest fuel can switch from left to right with distance 1 -> 1.
    strip = ("F..F","..BR")
    v = BlindView(strip,("###","..F",".BR"),(2,0),0,1,1,1,MOVES[1],True)
    flat = posterior(v,lambda batch,action:np.full(len(batch),.55))
    assert flat and (1,2) in flat[1] and np.allclose(flat[2][0],flat[2][1])
    skew = posterior(v,lambda batch,action:np.where(batch[:,0,18] < .025,.9,.1))
    assert not np.allclose(skew[2][0,0],skew[2][1,0])
    ratio = reweight([.9,.1])[0]
    assert np.isclose(ratio,(.85*.9+.15/8)/(.85+2*.15/8))
    actor = Policy(model())
    for last,moved in ((None,None),(MOVES[1],False)):
        obs = BlindView(v.memory,v.window,v.position,v.dx,v.dy,v.fuel_distance,v.repair_distance,last,moved)
        assert actor.encode(obs)[4] is None
    assert max(len(flat[0])*len(flat[1]),len(skew[0])*len(skew[1])) <= 36
    dump(out/"result.json",dict(diagonal_masks=len(masks),real_full_memory_included=True,
         previously_hidden_B=True,plateau_pair_included=True,constant_likelihood_equal=True,
         previous_fuel_prior=skew[2][0,0].tolist(),previous_fuel_conditional=skew[2][1,0].tolist(),
         smoothed_09_vs_01=ratio,fallback_start_and_block=True))


if __name__=="__main__":
    main()
