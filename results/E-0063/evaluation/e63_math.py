"""Independent finite marginalization over previous hypothetical memories and both readings."""
from pathlib import Path
import itertools,json,hashlib,sys
import numpy as np
root=Path("C:/Users/David/University/Diplom")
exp=root/"results/E-0063";sys.path[:0]=[str(exp),str(root/"results/E-0018"),str(root)]
from inference import posterior,previous_memories
from policy import MOVES,BlindView

m=("#########","#.......#","#.......#","#.....F.#","#.......#","#R......#","#.....B.#","#.......#","#########")
x,y=4,4;counts=[0,0]
def verify(v,masks,pairs,model_probs,observed):
    raw=np.array(model_probs).reshape(len(masks),len(pairs))
    p=(.85*raw+.15/8);p/=p.sum()
    want=np.zeros((2,2,3))
    for k,d in enumerate((v.fuel_distance,v.repair_distance)):
        if d is None:continue
        for direction in [-1,0,1]:
            ids=[j for j,h in enumerate(pairs) if np.sign(h[k]-d)==direction]
            want[0,k,1+direction]=len(ids)/len(pairs)
            want[1,k,1+direction]=p[:,ids].sum()
    assert np.allclose(want,observed,rtol=0,atol=1e-12)
for a in MOVES:
    dx,dy=a.value;q=x-dx,y-dy
    v=BlindView(m,("...","...","..."),(x,y),2,2,2,3,a,True)
    opts=previous_memories(m,(x,y),q)
    assert len(opts)==len(set(opts)) and opts[0]==m
    for vmem in opts:
        for xx in range(q[0]-1,q[0]+2):
            for yy in range(q[1]-1,q[1]+2):assert m[yy][xx]==vmem[yy][xx]
        assert vmem[3][6]=="F" and vmem[5][1]=="R"
    for varied in [False,True]:
        values=[]
        def likelihood(features,command):
            assert command==MOVES.index(a)
            out=np.linspace(.05,.95,len(features)) if varied else np.full(len(features),.71)
            values.extend(out);return out
        masks,pairs,p=posterior(v,likelihood)
        verify(v,masks,pairs,values,p)
        if not varied:assert np.allclose(p[0],p[1])
        counts[varied]+=1
for action,moved in [(None,None),(MOVES[0],False)]:
    v=BlindView(m,("...","...","..."),(x,y),2,2,2,3,action,moved)
    assert posterior(v,lambda *_:None) is None
out=dict(constant=counts[0],nonuniform=counts[1],fallback=2,
    inference=hashlib.sha256((exp/"inference.py").read_bytes()).hexdigest())
print(out)
(exp/"evaluation").mkdir(exist_ok=True)
(exp/"evaluation/marginalization-audit.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
