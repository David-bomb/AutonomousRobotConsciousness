"""Find and exhaustively confirm small cases in which the R paths rule out an F witness."""
from collections import Counter
from itertools import product
import random
from common import HERE,MOVES,Observation,Move,write
from search import strict,joint
from tiny import graph,dist,INF

def main():
    rng=random.Random(604399017);examples=[];counts=Counter()
    for trial in range(9000):
        w,h=8,7;s=(2,3);p=(1,3);goal=(6,1)
        grid=[['#' if x in (0,w-1) or y in (0,h-1) or rng.random()<.30 else '.' for x in range(w)] for y in range(h)]
        fs=rng.sample([(x,y) for x in (5,6) for y in range(1,h-1) if (x,y)!=goal],2)
        rs=rng.sample([(x,y) for x in range(3,7) for y in range(1,h-1) if (x,y) not in (*fs,goal)],2)
        for pt,ch in [(s,'.'),(p,'.'),(goal,'B'),*[(z,'F') for z in fs],*[(z,'R') for z in rs]]:grid[pt[1]][pt[0]]=ch
        apart=[(x,y) for x in range(1,w-1) for y in range(1,h-1) if grid[y][x] in '.#' and
               min(max(abs(x-a),abs(y-b)) for a,b in (s,p))>1]
        holes=rng.sample(apart,min(11,len(apart)));observed=[row[:] for row in grid]
        for x,y in holes:observed[y][x]='?'
        mem=tuple(''.join(r) for r in observed);win=tuple(r[1:4] for r in mem[2:5]);g=graph(grid);f=dist(g,fs);r=dist(g,rs)
        values=(f.get(s,INF),r.get(s,INF),f.get(p,INF),r.get(p,INF))
        if INF in values or values[0]<3:continue
        df,dr,of,orr=values;view=Observation(mem,win,s,4,-2,df,dr,df,30,Move.EAST,True)
        loose,_=strict(view,(of,orr),100000,1);ls={a for a,x in enumerate(loose) if x[0]==1}
        if len(ls)<2:continue
        jr,_,_=joint(view,(of,orr),100000,1);js={a for a,x in enumerate(jr) if x[0]!=0}
        counts['loose_ambiguous_sampled']+=1
        if not ls-js:continue
        true=set();compatible=0;number=0
        for bits in product('.#',repeat=len(holes)):
            for (x,y),c in zip(holes,bits):grid[y][x]=c
            g=graph(grid);f=dist(g,fs);r=dist(g,rs);number+=1
            if (f.get(s,INF),r.get(s,INF),f.get(p,INF),r.get(p,INF))!=values:continue
            compatible+=1;true|={a for a,z in g[s] if f.get(z)==df-1}
        assert true==js and true<ls and not any(x[0]==2 for x in jr)
        examples.append(dict(trial=trial,memory=mem,current=s,previous=p,goal=goal,readings=values,loose=sorted(ls),
            joint=sorted(js),exact=sorted(true),completions=number,compatible=compatible))
        if len(examples)>=6:break
    write(HERE/'counterexamples.json',dict(seed=604399017,counts=counts,examined=trial+1,examples=examples))
    print('conditional examples',len(examples),'examined',trial+1,flush=True)
if __name__=='__main__':main()
