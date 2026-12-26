"""Independent hand-calculable checks for E59. No environment or dataset is loaded."""
from pathlib import Path
import json
from math import isclose

eps=1e-5
def diff(f,x):
    return [(f(x)-f(x-eps))/eps,(f(x+eps)-f(x))/eps]
at_unique=diff(lambda c:min(c+2,5),1.)
at_tie=diff(lambda c:min(c+1,2),1.)
assert all(isclose(v,1,abs_tol=1e-9) for v in at_unique)
assert isclose(at_tie[0],1,abs_tol=1e-9) and at_tie[1]==0
branches=[(1,2,2,3),(2,1,2,3)]
assert all(a+b==3<c+d for a,b,c,d in branches)
rests=[3.,4.]
arbitrary=[5.,1.]
assert min(range(2),key=rests.__getitem__)==0
assert min(range(2),key=lambda i:rests[i]+arbitrary[i])==1
assert min(range(2),key=lambda i:rests[i]+1.)==0
# Two feasible physical first actions of equal unit expense and equal true length.
assert {i for i,d in enumerate([3,3,6]) if d+1==4} == {0,1}
# Both nearest stations share the same unknown segment, followed by distinct known tails.
# With scales on four orientation classes only the first entry can affect these rows.
jacobian=[[1,0,0,0],[1,0,0,0]]
changes=[2,-1]
assert jacobian[0]==jacobian[1] and changes[0]!=changes[1]
# A known exact route to the nearest F proves the current distance but not all neighbour distances.
# Graph s--a--b--F (known); s--c is known. c--h--F exists but h is unobserved.
# From s via c also costs 3. In the known-only graph d(c,F)=4 via s, in the true graph it is 2.
report=dict(unique_one_sided=at_unique,tied_one_sided=at_tie,indistinguishable_edge_weights=branches,
            zero_information_dimensions=3,rank_one_incompatible_residuals=changes,
            certified_current=3,known_neighbor=4,true_neighbor=2)
out=Path(__file__).with_name("e59-math-review.json")
out.write_text(json.dumps(report,indent=2),encoding="utf-8")
print(report)
