"""Synthetic K-MATH review with independent visibility and reachability calculations."""
import copy
from collections import Counter,deque
from itertools import product
from pathlib import Path
import math,json,sys,hashlib
import numpy as np
root=Path("C:/Users/David/University/Diplom")
exp=root/"results/E-0064"
sys.path[:0]=[str(exp),str(root/"results/E-0018"),str(root)]
from maze.environment import Environment, Status
from maze.levels import Level
from switch import BlindView, MOVES, PROGRAMS, flags, expert_index
def independent(v):
    m=v.memory;h=len(m);w=len(m[0]);x,y=v.position;g=x+v.dx,y+v.dy
    area=sum(c in "#.B" for row in m for c in row)>=2*math.ceil(math.sqrt(h*w))
    service=any(c in "FR" and all(m[b][a]!="?" for a in range(max(0,i-1),min(w,i+2))
                for b in range(max(0,j-1),min(h,j+2))) for j,row in enumerate(m) for i,c in enumerate(row))
    def road(p):
        a,b=p
        return 0<=a<w and 0<=b<h and (m[b][a] in ".BFR" or p==g)
    queue=deque([(x,y)]);seen={(x,y)}
    while queue:
        a,b=queue.popleft()
        for mv in MOVES:
            dx,dy=mv.value;p=a+dx,b+dy
            if p not in seen and road(p) and road((a+dx,b)) and road((a,b+dy)):
                seen.add(p);queue.append(p)
    return area,service,g in seen
def frames(env,depth,stats):
    v=BlindView.observe(env.view);cur=flags(v);assert cur==independent(v)
    if depth==0 or env.status is not Status.RUNNING:return
    for mv in MOVES:
        nxt=copy.deepcopy(env);nxt.step(mv);new=flags(BlindView.observe(nxt.view));assert all(not prior or latest for prior,latest in zip(cur,new))
        stats["transitions"]+=1;stats["hits"]+=not nxt.moved
        for i in range(3):stats[str(i)]+=new[i] and not cur[i]
        frames(nxt,depth-1,stats)
stats=Counter()
for rows in [["A...F","..#..","...RB"],["..#..","..A..",".#...","....B"]]:
    env=Environment(Level.parse("\n".join(["toy","100 100",*rows])));frames(env,3,stats)
base=Environment(Level.parse("fork\n100 100\n....A....B"))
def mv(dx):return next(m for m in MOVES if m.value==(dx,0))
clone=copy.copy(base);clone.step(mv(1));bad=copy.copy(base);bad.step(mv(-1))
ref=Environment(base.level);ref.step(mv(-1))
assert bad.view.memory!=ref.view.memory
base=Environment(base.level);one=copy.deepcopy(base);two=copy.deepcopy(base)
one.step(mv(1));two.step(mv(-1));assert two.view.memory==ref.view.memory
p=np.array([.30,.23,.22,.25]);q=np.array([.30,.32,.13,.25]);a=[2,1,1,4]
before=np.bincount(a,p,minlength=8);after=np.bincount(a,q,minlength=8)
assert np.allclose(before,after)
assert len(PROGRAMS)==len(set(PROGRAMS))==16
assert all(expert_index(j,(False,False,False))==j==expert_index(j,(True,True,True)) for j in range(4))
out=dict(signals=stats,shallow_leaks=True,independent_branch_matches=True,marginal_abs_change=float(abs(before-after).max()),
         source_hash=hashlib.sha256((exp/"switch.py").read_bytes()).hexdigest())
print(out)
(exp/"evaluation").mkdir(exist_ok=True)
(exp/"evaluation/pre-review-math.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
