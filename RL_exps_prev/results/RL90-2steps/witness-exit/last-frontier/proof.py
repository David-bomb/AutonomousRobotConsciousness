"""Independent true-grid witness identification, shortest commands, and physical verification."""
from collections import Counter,deque
from base import *
DIR=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
def graph(flat,w):
    n=len(flat);h=n//w;neighbors=[[] for _ in flat]
    for p,c in enumerate(flat):
        if c=='#':continue
        x,y=p%w,p//w
        for a,(dx,dy) in enumerate(DIR):
            xx,yy=x+dx,y+dy
            if not (0<=xx<w and 0<=yy<h):continue
            q=xx+yy*w
            if flat[q]!='#' and (not dx or not dy or (flat[p+dx]!='#' and flat[p+w*dy]!='#')):neighbors[p].append((a,q))
    return neighbors
def bfs(links,start):
    ds=[10000]*len(links);ds[start]=0;t=deque([start])
    while t:
        p=t.popleft();d=ds[p]+1
        for a,q in links[p]:
            if ds[q]>d:ds[q]=d;t.append(q)
    return ds
def route(links,p,target,d):
    actions=[]
    while p!=target:
        a,p=next((a,q) for a,q in links[p] if d[q]==d[p]-1);actions.append(a)
    return actions
class Physical:
    def __init__(self,row):
        self.grid=''.join(row['grid']).replace('A','.');self.w=len(row['grid'][0]);self.h=len(row['grid']);self.p=''.join(row['grid']).index('A');self.b=self.grid.index('B');self.f=row['fuel'];self.hp=row['health'];self.t=0;self.state='RUNNING';self.s=set();self.revealed={};self.memory=bytearray(c if c in (70,82) else 63 for c in self.grid.encode());self.reveal()
    def reveal(self):
        x=self.p%self.w;y=self.p//self.w
        for j in range(max(0,y-1),min(self.h,y+2)):
            for i in range(max(0,x-1),min(self.w,x+2)):
                q=j*self.w+i;self.memory[q]=ord(self.grid[q])
    def move(self,a):
        assert self.state=='RUNNING';x=self.p%self.w;y=self.p//self.w;dx,dy=DIR[a];nx=x+dx;ny=y+dy;q=nx+ny*self.w
        moved=0<=nx<self.w and 0<=ny<self.h and self.grid[q]!='#' and (not dx or not dy or (self.grid[self.p+dx]!='#' and self.grid[self.p+dy*self.w]!='#'))
        self.t+=1;self.f-=1;self.hp-=int(self.t%2==0)
        if moved:
            self.p=q;k=self.grid[q]
            if k=='F':self.f=100;self.s.add(k)
            if k=='R':self.hp=100;self.s.add(k)
        self.state='SUCCESS' if self.p==self.b else 'EMPTY' if self.f==0 else 'BROKEN' if self.hp==0 else 'LIMIT' if self.t>=8*len(self.grid) else 'RUNNING'
        self.reveal();return moved
def prove(row):
    flat=''.join(row['grid']);w=len(row['grid'][0]);links=graph(flat,w);A=flat.index('A');B=flat.index('B');sites=[i for i,k in enumerate(flat) if k in 'FR']
    distances={p:bfs(links,p) for p in [A,B,*sites]};base=distances[A][B];assert base==row['direct'];pairs=[];loose=[]
    for i in sites:
        for j in sites:
            if flat[i]==flat[j]:continue
            a=distances[A][i];d=distances[i][j];b=distances[B][j]
            if 4<=d<=43 and b<=93 and d+b<=99:loose.append([i,j])
            small,large=(row['fuel'],row['health']) if flat[i]=='F' else (row['health'],row['fuel'])
            if not (4<=a<=min(27,base//2) and a+distances[B][i]>=base+2 and small==a+row['first_witness_margin'] and large==a+d+row['second_witness_margin'] and 4<=d<=43 and large<min(base,100) and b<=93 and d+b<=99):continue
            rest=[k for k in sites if k not in (i,j)]
            if not all(distances[A][k]>=4 and distances[A][k]+distances[B][k]>base for k in rest):continue
            ri=route(links,A,i,distances[i]);rj=route(links,i,j,distances[j]);rb=route(links,j,B,distances[B])
            e=Physical(row);aa=ri+rj+rb
            for move in aa:assert e.move(move)
            assert e.state=='SUCCESS' and e.t==a+d+b
            pairs.append(dict(i=i,j=j,Ai=a,ij=d,jB=b,actions=bytes(aa).hex(),diagonal=sum(k>=4 for k in aa),fuel=e.f,health=e.hp))
    assert pairs,(row['name'],row['geometry'])
    return dict(geometry=row['geometry'],loose=loose,constructed=pairs)
def main():
    folder=P/'witnesses';folder.mkdir(exist_ok=True);summary=Counter();train=P/'train-1600.jsonl';lines=[]
    with TRAIN.open('rb') as f:
        for idx,line in enumerate(f):
            if idx==1600:break
            lines.append(line);r=json.loads(line);p=folder/f'{idx:04}.json'
            if not p.exists():write(p,prove(r))
            z=read(p);summary.update(maps=1,pairs=len(z['constructed']),ambiguous_origin=int(len(z['constructed'])>1),moves=sum(len(w['actions'])//2 for w in z['constructed']),diagonal=sum(w['diagonal'] for w in z['constructed']))
    train.write_bytes(b''.join(lines));assert summary['maps']==1600;write(P/'witness-proof.json',dict(counts=summary,train_sha=sha(train),source_sha=sha(TRAIN)))
    print(summary,flush=True)
if __name__=='__main__':main()
