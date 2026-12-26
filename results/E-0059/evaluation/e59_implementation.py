"""Independent pre-pilot E59 checks on hand-specified mathematical graphs and static observations."""
import json
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch

src=Path("C:/Users/David/University/Diplom/results/E-0059")
sys.path.insert(0,str(src))
import fit
from scipy.sparse.csgraph import dijkstra
from metric import Board,Encoder,Model,BlindView

torch.set_num_threads(1);torch.manual_seed(59108)
# Two optimal actions, one suboptimal, target under wheels, and fully disconnected target.
gt=np.array([[4,3,3,5],[2,1,3,3],[0,1,1,1],[np.inf]*4])
pred=np.array([[4,5,3,8],[2,3,1,4],[0,1,1,1],[1e4]*4])
assert fit.correct_steps(pred,gt,3)==(1,2,1)
blocked=Board(("..#..",),0)
p=torch.tensor(blocked.penalty,dtype=torch.float64,requires_grad=True)
active,raw=fit.active_lengths(blocked,p,np.array([0]),[0,1,4])
assert np.isinf(raw[0,2]) and active[0,2].item()==0 and active[0,1].item()==1
# Unique 1-D path with targets B/F, both directions, a shared symmetric perturbation and a self-pair.
line=Board((".F?..B",),5)
x=torch.tensor(line.penalty,dtype=torch.float64,requires_grad=True)
positions=[0,1,4,5]
lengths,ref=fit.active_lengths(line,x,np.array([0,1]),positions)
np.testing.assert_allclose(lengths.detach().numpy(),ref,rtol=0,atol=1e-14)
delta=np.isin(line.start,[2,3])&np.isin(line.end,[2,3])
lengths.sum().backward()
grad=x.grad.detach().numpy()@delta
def total(t):
    return dijkstra(line.graph(line.penalty+t*delta),indices=line.sites)[:,positions].sum()
fd=(total(1e-5)-total(-1e-5))/(2e-5)
assert abs(grad-fd)<1e-8
memory=("#########","#....??F#","#....??R#","#....???#","#########")
goal=33
def view(x):
    y=2
    win=tuple(r[x-1:x+2] for r in memory[y-1:y+2])
    return BlindView(memory,win,(x,y),goal%9-x,goal//9-y,7-x,7-x,None,None)
a,b=view(2),view(3)
model=Model().eval()
with torch.no_grad():
    model.cost.output.weight.normal_(0,2.)
    model.cost.output.bias.normal_(0,.4)
encoder=Encoder(model,"calibrated")
board,penalty=encoder.board(memory,goal)
base=encoder.geometry(memory,goal)
orig=encoder.route._encode
captured=[]
def probe(v):
    fields=encoder.route.geometry(v.memory,goal)
    assert all(f is g for f,g in zip(fields[1:],base[1:]))
    captured.append(fields[0].copy())
    return orig(v)
encoder.route._encode=probe
for v in [a,b,a]:
    out=encoder.encode(v)
    fresh=Encoder(model,"calibrated").encode(v)
    for left,right in zip(out,fresh):np.testing.assert_array_equal(left,right)
assert len(captured)==2 and not np.array_equal(captured[0],captured[1])
# With untrained head replaced by a nonzero head, compare every directed pair exactly.
graph=board.graph(penalty)
gaps=(graph-graph.T).tocoo()
asym=float(np.max(np.abs(gaps.data),initial=0))
# With real options and a disconnected true station, ensure the objective excludes inf-inf and remains differentiable.
m=("#######","#..#F.#","#..#..#","#######")
v=BlindView(m,tuple(row[0:3] for row in m[0:3]),(1,1),1,1,None,None,None,None)
board2=Board(m,16)
true=dijkstra(board2.graph(board2.penalty),indices=board2.sites,unweighted=True)
rawp=torch.tensor(board2.penalty,dtype=torch.float64,requires_grad=True)
loss,_=fit.objective(board2,v,rawp,np.arange(len(board2.sites)),true)
loss.backward()
assert torch.isfinite(loss) and torch.isfinite(rawp.grad).all()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
report=dict(correct_steps=[1,2,1],finite_derivative=float(grad),finite_difference=float(fd),selected_fields=2,
            aba_encodes=3,other_fields_unchanged=6,asymmetric_directed_entries=int(gaps.nnz),max_reverse_edge_difference=asym,
            files={p.name:sha(p) for p in (src/"fit.py",src/"metric.py",src/"common.py",src/"itinerary_base.py")})
out=src/"evaluation"/("implementation-"+report["files"]["metric.py"][:8]+".json")
out.write_text(json.dumps(report,indent=2),encoding="utf-8")
print(report)
