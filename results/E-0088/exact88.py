"""Independent finite enumeration with rational probabilities on a single possible annulus."""
import itertools
from fractions import Fraction as Q
from math import comb
from data88 import begin,split,bank,write
from actor88 import MOVES,readings_mask
from grammar88 import draw,paths,np
from maze.grid import destination,wave
def enumerate_worlds(mode):
    outer=np.zeros((7,8),np.uint8);outer[[0,-1],:]=1;outer[:,[0,-1]]=1
    yield outer,Q(80,81)
    core=outer.copy();core[[2,4],2:6]=1;core[2:5,[2,5]]=1
    choices=[[(1,x) for x in range(2,6)],[(y,6) for y in range(2,5)],[(5,x) for x in range(2,6)],[(y,1) for y in range(2,5)]]
    for mask in range(16):
        sides=[i for i in range(4) if mask>>i&1];num=len(sides)
        if mode=="J" and num not in (1,2,3):continue
        p=Q(1,16) if mode=="I" else Q((0,1,2,1)[num],4*comb(4,num))
        for i in sides:p/=len(choices[i])
        for coords in itertools.product(*(choices[i] for i in sides)):
            a=core.copy()
            for pt in coords:a[pt]=1
            yield a,p/81

def bfs(a):
    grid=tuple("".join("." if c else "#" for c in row) for row in a)
    y,x=(int(z[0]) for z in np.where(a));start=(x,y);w=a.shape[1];p=y*w+x
    d,first,conn=paths(np.ascontiguousarray(a[None]),p)
    reach={pt:l for pt,l,_ in wave(grid,[start])}
    assert conn[0]==(len(reach)==a.sum())
    for y,x in np.ndindex(a.shape):
        t=y*w+x;length=reach.get((x,y),-1);assert length==d[0,t]
        mask=0
        if length>0:
            reverse={pt:l for pt,l,_ in wave(grid,[(x,y)])}
            for i,m in enumerate(MOVES):
                if reverse.get(destination(grid,start,m))==length-1:mask|=1<<i
        assert first[0,t]==mask
    assert readings_mask(d,[[],[]],[None,None]).all()
    inds=np.flatnonzero(d[0]>=0)
    assert readings_mask(d,[inds,[]],[0,None]).all()
    return len(reach)
def main():
    out=begin("RG00");groups=split(bank("fit"));write(out/"split.json",{k:[r["name"] for r in v] for k,v in groups.items()})
    top=(1,3);three=[top,(5,4),(3,1)];right=[(y,6) for y in range(2,5)]
    cases={"empty":([],[]),"top":([top],[]),"three":(three,[]),"four_specific":(three+[right[1]],[]),
       "three_no_right":(three,right),"top_no_right":([top],right),"two_top":([top,(1,4)],[]),
       "corner":([(1,1)],[]),"wall_perimeter":([],[(0,1)]),"stop":([],[ (2,2)]),"public_mark":([(2,3)],[])}
    report={};sample=[];worst=0
    for mode in "IJ":
        worlds=list(enumerate_worlds(mode));assert sum(p for a,p in worlds)==1;ms={};results=[]
        for name,(road,wall) in cases.items():
            mass=sum((p for a,p in worlds if all(a[pt] for pt in road) and all(not a[pt] for pt in wall)),Q(0));ms[name]=mass
            template=np.zeros((7,8),np.uint8)
            for pt in road:template[pt]=2
            for pt in wall:template[pt]=1
            for frame,swap,flip in itertools.product(range(2),repeat=3):
                obs=template.T if swap else template
                if flip:obs=np.flip(obs,axis=1)
                if frame:obs=np.pad(obs,1,constant_values=1)
                arr,d=draw(np.ascontiguousarray(obs),mode,8800,k=1,fixture=frame*2+swap)
                err=abs(float(mass)-d["mass"]);worst=max(err,worst)
                results.append(dict(case=name,frame=frame,swap=swap,flip=flip,exact=str(mass),kernel=d))
                assert err<1e-10
        cond=1-ms["three_no_right"]/ms["three"];one=1-ms["top_no_right"]/ms["top"]
        assert cond==(0 if mode=="J" else Q(1,2)) and one==(Q(5,12) if mode=="J" else Q(1,2))
        obs=np.zeros((7,8),np.uint8)
        for pt in three:obs[pt]=2
        arr,d=draw(obs,mode,8800,k=512,fixture=0)
        seen=arr[:,2:5,6].any(1);ratio=float(seen.mean());assert abs(ratio-float(cond))<=.10
        sample.extend([bfs(a) for a in arr[:4]]);report[mode]=dict(histories=len(worlds),cases=results,three_right=str(cond),top_right=str(one),fourth_count=int(seen.sum()),K=len(arr),fourth_rate=ratio)
    for a in (np.ones((2,2),np.uint8),np.eye(3,dtype=np.uint8),np.pad(np.ones((3,4),np.uint8),1)):sample.append(bfs(a))
    _,limited=draw(np.zeros((7,8),np.uint8),"J",8800,k=1,cap=1,fixture=0);assert limited["reason"]=="budget"
    write(out/"result.json",dict(laws=report,bfs_reached=sample,limit=limited,max_error=worst))
    print("RG00",worst,len(sample),flush=True)
if __name__=="__main__":main()

