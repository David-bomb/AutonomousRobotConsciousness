"""Check native articulation masks against explicit component walks, including positive synthetic pockets."""
from collections import Counter
from itertools import combinations
import random
from audit_fuel_gradient import Board
from closed_branch_pilot import inspect,masks
from resource_pocket_trials import masks as optimistic
from prepare_wave3 import HERE,SURVEY,encode,put,digest


def main():
    rng=random.Random(291144201);stats=Counter()
    for i in range(75):
        w,h=11,9
        cells=[p for p in range(w*h) if 0<p%w<w-1 and 0<p//w<h-1]
        flat=bytearray(b"#"*(w*h))
        for p in cells:
            if rng.random()<.60:flat[p]=46
        sites=rng.sample([p for p in cells if flat[p]==46],6)
        for p,k in zip(sites,b"ABFFRR"):flat[p]=k
        def board(data):
            return Board(dict(grid=[data[j*w:(j+1)*w].decode() for j in range(h)],fuel=40,health=21))
        b=board(flat);hidden=rng.sample([p for p in cells if p not in sites],4)
        origin=bytearray(b.tiles.encode());public=origin.copy()
        for p in hidden:public[p]=63
        for raw in (bytes(origin),bytes(public)):
            fast=masks(raw,w,h,b.goal)
            for p in cells:
                if raw[p] in b"#?":continue
                expected,_=inspect(b,raw,p);assert expected==fast[p]
                stats.update(strict_states=1,strict_flagged=expected.bit_count())
        bound=optimistic(bytes(public),w,h,b.goal)
        for count in range(5):
            for doors in combinations(hidden,count):
                other=flat.copy()
                for p in hidden:other[p]=46 if p in doors else 35
                world=board(other);true_raw=world.tiles.encode()
                for p in cells:
                    if p not in world.table or public[p]==63:continue
                    legal=sum(1<<j for j,q in enumerate(world.table[p]) if q!=p)
                    proposed=bound[p]&legal
                    if not proposed:continue
                    # The optimistic alternative can itself be an unconfirmed road on these deliberately
                    # disconnected synthetic maps. Verify the directed component property without requiring
                    # the alternate to remain present in every completion.
                    from closed_branch_pilot import component
                    targets={world.goal,*world.points["F"],*world.points["R"]}
                    assert p not in targets
                    for j,q in enumerate(world.table[p]):
                        if proposed&(1<<j):
                            assert not component(q,p,lambda z:world.table[z])&targets
                            stats["optimistic_true_edges"]+=1
                stats["complete_graphs"]+=1
    assert stats["strict_flagged"]>0 and stats["optimistic_true_edges"]>0
    put(SURVEY/"closed-branch-small.json",encode(dict(stats=stats,seed=291144201,strict=digest(SURVEY/"closed_branch.dll"),
        optimistic=digest(SURVEY/"resource_pockets.dll"),source=digest(HERE/"audit_closed_branches.py"))));print(stats,flush=True)


if __name__=="__main__":main()
