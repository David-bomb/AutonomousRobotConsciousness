"""Compare native probe planning with exhaustive rankings on small observed decision trees."""
from functools import lru_cache
from itertools import permutations
import ctypes as ct
import json
import numpy as np
from feedback_tree import HERE,native,floating


def enumerate_values(acts,views,weights):
    depth=acts.shape[1]
    @lru_cache(None)
    def best(ids,step,budget):
        if budget<0:return 0.
        if step==depth:return sum(weights[i] for i in ids)
        directions=sorted({int(acts[i,step]) for i in ids})
        return max(order_value(ids,step,budget,order) for order in permutations(directions))

    def order_value(ids,step,budget,order):
        total=0.
        for rank,direction in enumerate(order):
            if rank>budget:break
            by_window={}
            for i in ids:
                if acts[i,step]==direction:
                    signature=int(views[i,step+1]) if step+1<depth else 0
                    by_window.setdefault(signature,[]).append(i)
            for branch in by_window.values():total+=best(tuple(branch),step+1,budget-rank)
        return total
    ids=tuple(range(len(acts)));result=np.zeros((8,5))
    for a in range(8):
        others=sorted({int(u) for u in acts[:,0]}-{a})
        for b in range(5):
            result[a,b]=max(order_value(ids,0,b,(a,*rest)) for rest in permutations(others))
    return result


def main():
    fn=native().check_probe_tree
    byte=np.ctypeslib.ndpointer(np.uint8,flags="C_CONTIGUOUS")
    fn.argtypes=[byte,byte,floating,ct.c_int,ct.c_int,floating];fn.restype=None
    rng=np.random.default_rng(29113011);count=0
    for n in (2,7,23):
        for depth in (1,2,3,4):
            for _ in range(3):
                a=rng.integers(0,3,size=(n,depth),dtype=np.uint8)
                v=rng.integers(0,3,size=(n,depth),dtype=np.uint8);v[:,0]=0
                m=rng.uniform(.05,2,size=n);out=np.zeros((8,5))
                fn(a,v,m,n,depth,out)
                assert np.allclose(out,enumerate_values(a,v,m),atol=1e-9,rtol=0)
                count+=out.size
    report=dict(ensembles=36,first_action_budget_pairs=count,depths=[1,2,3,4],atol=1e-9)
    (HERE/"probe-tree-audit.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report,flush=True)


if __name__=="__main__":main()
