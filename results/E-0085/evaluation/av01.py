"""AV01. Перечисление полных лент без использования исходников автора."""
from itertools import product
from pathlib import Path
import json
import time
import numpy as np

HERE=Path(__file__).parent
OFF=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))

def step(grid,at,act):
    x,y=at
    dx,dy=OFF[act]
    nx,ny=x+dx,y+dy
    if not (0<=nx<len(grid[0]) and 0<=ny<len(grid)):
        return None
    if grid[ny][nx]=="#" or (dx and dy and (grid[y][nx]=="#" or grid[ny][x]=="#")):
        return None
    return nx,ny

def brute(grid,start,ends,pi,p):
    h=p.shape[1];m=pi@p.transpose(1,0,2)
    result=np.zeros((2,8))
    for seq in product(range(8),repeat=h):
        pos=start
        for a in seq:
            pos=step(grid,pos,a)
            if pos is None or pos in ends:
                break
        if pos is not None:
            v=p[:,np.arange(h),np.array(seq)]
            result[0,seq[0]]+=pi@np.prod(v,axis=1)
            result[1,seq[0]]+=np.prod(m[np.arange(h),np.array(seq)])
    return result

def recurrence(grid,start,ends,pi,p):
    n=len(grid)*len(grid[0]); width=len(grid[0]); horizon=p.shape[1]
    trans=np.full((n,8),n,int)
    for y,row in enumerate(grid):
        for x,char in enumerate(row):
            if char=="#":
                continue
            for a,(dx,dy) in enumerate(OFF):
                xx,yy=x+dx,y+dy
                if 0<=xx<width and 0<=yy<len(grid) and all(grid[i][j]!="#" for i,j in
                    ((yy,xx),(yy,x),(y,xx))):
                    trans[y*width+x,a]=yy*width+xx
    laws=np.concatenate([p,np.einsum("k,kta->ta",pi,p)[None]],axis=0)
    ret=[]
    terminal=[y*width+x for x,y in ends]
    for law in laws:
        v=np.ones(n+1);v[n]=0
        for t in range(horizon-1,0,-1):
            v[:n]=np.sum(v[trans]*law[t],1)
            v[terminal]=1.
        ret.append(law[0]*v[trans[start[1]*width+start[0]]])
    return np.stack([pi@np.array(ret[:-1]),ret[-1]])

def main():
    before=time.perf_counter()
    rng=np.random.default_rng(85191)
    cases=[];max_error=0.
    def check(grid,start,ends,pi,p,label):
        nonlocal max_error
        ex=brute(grid,start,ends,pi,p);dp=recurrence(grid,start,ends,pi,p)
        error=float(abs(ex-dp).max()); max_error=max(max_error,error)
        assert error<1e-10
        assert np.allclose(pi@p[:,0],np.einsum("k,kta->ta",pi,p)[0],atol=1e-15)
        if p.shape[1]==1 or len(pi)==1:
            assert np.allclose(ex[0],ex[1],atol=1e-12)
        cases.append(dict(label=label,grid=grid,start=start,absorbers=sorted(ends),
                          pi=pi.tolist(),prob=p.tolist(),enumerated=ex.tolist(),dp=dp.tolist(),
                          error=error))
        return ex
    for case in range(12):
        h,w=3+case%3,3+(case//3)%3
        g=rng.choice(list(".?#"),size=(h,w),p=[.62,.16,.22])
        start=(w//2,h//2);g[start[1],start[0]]="."
        g[0,0]="R";g[-1,-1]="B"
        grid=tuple("".join(row) for row in g)
        for H in range(1,5):
            ncomp=1 if case%4==0 else 4
            pi=rng.dirichlet(np.ones(ncomp))
            p=rng.dirichlet(np.ones(8),size=(ncomp,H))
            check(grid,start,{(0,0),(w-1,h-1)},pi,p,"seeded")
    pi=np.array([.2,.2,.3,.3]);p=np.zeros((4,2,8))
    p[:2,0,1]=1;p[:2,1,1]=1;p[2:,0,0]=1;p[2:,1,4]=1
    ex=check(("..#","A.B"),(0,1),{(2,1)},pi,p,"action flip")
    assert ex[0].argmax()==1 and ex[1].argmax()==0
    assert np.allclose(ex[:,[0,1]],[[0,.4],[.24,.16]])
    one=np.ones(1)
    p=np.zeros((1,2,8));p[:,0,1]=1;p[:,1,0]=1
    for ends in ({(1,0),(2,0)},{(1,0)}):
        assert check(("AFB",),(0,0),ends,one,p,"absorbed before invalid N")[0].sum()==1
    assert check(("AFB",),(0,0),{(2,0)},one,p,"other service not terminal")[0].sum()==0
    p=np.zeros((1,1,8));p[0,0,5]=1
    for grid,expected in [(("A#",".B"),0),(("A.","#B"),0),(("A?",".B"),1),(("AF",".B"),1)]:
        assert check(grid,(0,0),{(1,1)},one,p,"diagonal supports")[0].sum()==expected
    with (HERE/"AV01.json").open("x",encoding="utf-8") as f:
        json.dump(dict(seed=85191,seconds=time.perf_counter()-before,max_error=max_error,
                       comparisons=len(cases),cases=cases),f,ensure_ascii=False)
    print("AV01",len(cases),max_error)
if __name__=="__main__":
    main()

