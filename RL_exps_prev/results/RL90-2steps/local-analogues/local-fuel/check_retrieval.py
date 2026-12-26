"""Independent scalar nearest-neighbour implementation, exact labels, D4 and alias checks."""
from collections import defaultdict,deque
from pathlib import Path
from statistics import median
import itertools,json,math,os,struct,tempfile,time
import numpy as np
from common import HERE,SOURCE,rows,env,step,restore,q9,read,write,sha,legal,MOVES,Status
from analogs import native,encode,query
from controller import fields,selected
D=tuple(m.value for m in MOVES);fmt=struct.Struct("<QH8B6b");assert fmt.size==24
def rotate(x,y,t):
    if t&1:x,y=y,x
    return (-x if t&2 else x),(-y if t&4 else y)
def orientations(patch,args):
    for t in range(8):
        a=list(map(int,args));move=rotate(a[0],a[1],t);pos=a[6:8];shape=a[8:10]
        if t&1:pos=pos[::-1];shape=shape[::-1]
        for i in range(2):
            if t&(2<<i):pos[i]=shape[i]-1-pos[i]
        offsets=[rotate(a[i],a[i+1],t) if a[i]!=100 else (100,100) for i in (10,12,14)]
        v=bytearray(b"?"*49)
        for j in range(7):
            for i in range(7):
                x,y=rotate(i-3,j-3,t);v[(y+3)*7+x+3]=patch[j*7+i]
        yield bytes(v),np.array([*move,*a[2:6],*pos,*shape,*sum((list(x) for x in offsets),[])],np.int32),[D.index(rotate(x,y,t)) for x,y in D]
def reference(data,patch,args,mode):
    geo={};nvisit=0
    for s,q,mapping in orientations(patch,args):
        prior=D.index(tuple(q[:2]));mask=sum((c!=63)<<i for i,c in enumerate(s));wall=sum((c==35)<<i for i,c in enumerate(s))
        pat=sum((s[(dy+3)*7+dx+3]==35)<<i for i,(dx,dy) in enumerate(D))
        for rw,g,pattern,df,dr,par,fl,fh,rl,rh,bx,by,fx,fy,rx,ry in data:
            if pat!=pattern or abs(df-q[2])>2:continue
            nvisit+=1;c=5*abs(df-q[2])+min(12,abs(dr-q[3]));bit=1<<prior
            if mode!=1:c+=3*((wall^rw)&mask).bit_count()
            if mode!=2:c+=7*int((int(bool(fh&bit))-int(bool(fl&bit)))!=q[4])+7*int((int(bool(rh&bit))-int(bool(rl&bit)))!=q[5])
            if mode!=4:c+=int((par%2)!=(q[6]%2))+int((par//2)!=(q[7]%2))
            if mode!=3:
                c+=min(6,max(abs(q[10]-bx),abs(q[11]-by))//3)
                for k,tx,ty in ((12,fx,fy),(14,rx,ry)):
                    if q[k]!=100:c+=min(8,max(abs(q[k]-tx),abs(q[k+1]-ty)))
            prev=geo.get(g,(999999,[]))
            if c<=prev[0]:
                votes=prev[1] if c==prev[0] else [];votes.append([int(bool(fl&(1<<a))) for a in mapping]);geo[g]=(int(c),votes)
    if not geo:return np.full(8,.5),[nvisit,0,0,-1]
    cs=sorted(c for c,_ in geo.values());cut=cs[min(len(cs),48)-1];num=0;total=2;out=np.ones(8)
    for g,(cost,votes) in sorted(geo.items()):
        if cost>cut:continue
        num+=1;w=math.exp(-(cost-cs[0])/6);out+=w*np.mean(votes,axis=0);total+=w
    return out/total,[nvisit,len(cs),num,cs[0]]
def main():
    events=[(r,e) for r in rows("bank-104") for e in read(HERE/"prefixes-bank-104"/(r["name"]+".json"))["events"]][:40]
    assert events;native().clear_index();source=[]
    with SOURCE.open(encoding="utf8") as f:
        for i,line in enumerate(itertools.islice(f,6000,6024)):
            r=json.loads(line);g=r["grid"];source.append(r);native().add_grid("".join(g).encode(),len(g[0]),len(g),i)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        path=Path(tmp)/"oracle.bin";n=native().store_index(os.fsencode(path));data=list(fmt.iter_unpack(path.read_bytes()[16:]));assert len(data)==n
        scalar=0
        for r,e in events[:8]:
            patch,args=encode(restore(e["view"]),e["old"])
            for mode in range(5):
                pred,stats=query(patch,args,mode);ref,numbers=reference(data,patch,args,mode)
                assert np.allclose(pred,ref,atol=1e-13,rtol=0) and stats.tolist()==numbers;scalar+=1
    # Compare complete hidden-map labels independently by matching each centre's 7x7, F/R and goal offsets.
    labels=0
    annotated={(r["name"],):env(r) for r in source}
    for walls,g,pat,df,dr,par,fl,fh,rl,rh,bx,by,fx,fy,rx,ry in data:
        r=source[g];w=len(r["grid"][0]);e=annotated[(r["name"],)];gx,gy=e.level.goal;x,y=gx-bx,gy-by
        assert r["grid"][y][x]!="#" and e._lengths["F"][x,y]==df and e._lengths["R"][x,y]==dr
        for i,(dx,dy) in enumerate(D):
            dest=x+dx,y+dy;grid=r["grid"];ok=all(grid[j][k]!="#" for k,j in (dest,(x+dx,y),(x,y+dy)))
            for field,lo,hi in (("F",fl,fh),("R",rl,rh)):
                d=e._lengths[field];assert bool(lo&(1<<i))==(ok and d[dest]<d[x,y]);assert bool(hi&(1<<i))==(ok and d[dest]>d[x,y])
        labels+=1
    performance={};d4=0
    for name in ("pilot.bin","index.bin"):
        assert native().load_index(os.fsencode(HERE/name))>0;times=[];sizes=[]
        for _,e in events:
            patch,args=encode(restore(e["view"]),e["old"]);start=time.perf_counter();p,st=query(patch,args,0);times.append(time.perf_counter()-start);sizes.append(st.tolist())
            if len(times)<=8:
                for mod in range(5):
                    expected,st=query(patch,args,mod)
                    for v,a,ix in orientations(patch,args):
                        actual,stats=query(v,a,mod);assert np.allclose(actual[ix],expected,atol=1e-12,rtol=0) and np.array_equal(st,stats);d4+=1
        performance[name]=dict(queries=len(times),milliseconds=np.quantile(times,[0,.5,.95,1]).__mul__(1000).tolist(),counts=sizes)
    # Perturb only unobserved ordinary cells. Require identical sensor history and public observations from A.
    aliases=[];lookup=read(HERE/"choice.json")["threshold"] if (HERE/"choice.json").exists() else .2
    for r,ev in events:
        if len(aliases)>=10:break
        v=restore(ev["view"]);pair=tuple(ev["old"]);p=fields(v,pair);grid=r["grid"];found=False
        for y,row in enumerate(v.memory):
            if found:break
            for x,ch in enumerate(row):
                if ch!="?" or x<1 or y<1 or x>=len(row)-1 or y>=len(grid)-1 or grid[y][x] not in ".#":continue
                gg=list(grid);s=list(gg[y]);s[x]="." if s[x]=="#" else "#";gg[y]="".join(s);other=dict(r,grid=gg)
                try:
                    e=env(other);old=(None,None)
                    for a in ev["prefix"]:old=step(e,int(a))
                    if e.status is not Status.RUNNING or e.view!=v or old!=pair:continue
                except (KeyError,AssertionError,ValueError):continue
                own=int(q9(e.view,old).argmax());assert own==ev["own"];z=fields(e.view,old)
                assert z==p and selected(z,own,"full",lookup)==selected(p,own,"full",lookup)
                aliases.append(dict(geometry=r["geometry"],position=[x,y],original=grid[y][x],new=gg[y][x],step=ev["step"],same_scores=True));found=True;break
    assert len(aliases)>=5
    write(HERE/"retrieval-checks.json",dict(scalar=scalar,independent_labelled_centres=labels,symmetry_checks=d4,aliases=aliases,performance=performance))
    print("independent retrieval checks",scalar,labels,d4,len(aliases),{k:v["milliseconds"] for k,v in performance.items()},flush=True)
if __name__=="__main__":main()
