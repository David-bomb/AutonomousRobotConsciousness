"""Independent maze physics and label checker, using only original grid and action strings."""
from pair_common import HERE,read,write,sha
from collections import Counter,deque,defaultdict
import hashlib
import json
import numpy as np

DXY=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))

def fingerprint(grid):
    b=tuple("".join("#" if c=="#" else "." for c in row) for row in grid);forms=[]
    for _ in range(4):
        forms.extend(("\n".join(b),"\n".join(reversed(b))));b=tuple("".join(row) for row in zip(*reversed(b)))
    return hashlib.sha256(min(forms).encode()).hexdigest()

class Ledger:
    def __init__(self,row):
        grid=row["grid"];self.grid=grid;self.start=(row["fuel"],row["health"])
        cells={(x,y) for y,r in enumerate(grid) for x,c in enumerate(r) if c!="#"}
        self.symbol={p:grid[p[1]][p[0]] for p in cells}
        self.source=next(p for p in cells if self.symbol[p]=="A")
        self.edges={}
        for x,y in cells:
            self.edges[(x,y)]={a:(x+dx,y+dy) for a,(dx,dy) in enumerate(DXY)
                               if (x+dx,y+dy) in cells and (x+dx,y) in cells and (x,y+dy) in cells}
        self.distances=[]
        for kind in "FR":
            d={p:0 for p in cells if self.symbol[p]==kind};q=deque(d)
            while q:
                p=q.popleft()
                for other in self.edges[p].values():
                    if other not in d:d[other]=d[p]+1;q.append(other)
            self.distances.append(d)
        self.limit=8*len(grid)*len(grid[0])

    def replay(self,actions,at=(),terminal=True):
        at=set(at);info={};p=self.source;f,h=self.start;old=[None,None];finished="RUNNING";first=None;kinds=set()
        for i,c in enumerate(actions):
            assert finished=="RUNNING";a=int(c);nxt=self.edges[p][a]
            now=[d[p] for d in self.distances];after=[d[nxt] for d in self.distances]
            if i in at:
                labels=[[d[p]-d[self.edges[p][b]] if b in self.edges[p] else -9 for b in range(8)] for d in self.distances]
                info[i]=dict(position=list(p),stock=[f,h],previous=old,gauge=now,next=after,labels=labels,chosen=a)
            old=now;p=nxt;f-=1;h-=int((i+1)%2==0);symbol=self.symbol[p]
            if symbol in "FR":
                first=first or [i+1,symbol];kinds.add(symbol)
                if symbol=="F":f=100
                else:h=100
            if symbol=="B":finished="SUCCESS"
            elif f==0:finished="EMPTY"
            elif h==0:finished="BROKEN"
            elif i+1==self.limit:finished="LIMIT"
        if terminal:assert finished!="RUNNING"
        return dict(outcome=finished,steps=len(actions),first=first,both=len(kinds)==2,end=[list(p),f,h]),info

