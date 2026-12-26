"""Independent inverse enumeration and literal unpruned simulator checks on short cases."""
from collections import deque,Counter
from copy import copy
from itertools import product
from common import HERE,MOVES,Environment,Level,Status,restore,legal,w9,step,read,write
from history import evaluate,Footprint
from maze.grid import wave

def origins_python(grid,v,bound):
    w,h=len(grid[0]),len(grid);p=v.position
    centres={(x,y) for y,row in enumerate(v.memory) for x,c in enumerate(row) if c not in "?#" and
             all(v.memory[y+dy][x+dx]!="?" for dx,dy in product((-1,0,1),repeat=2))}
    distances={p:0};q=deque([p])
    while q:
        x,y=q.popleft()
        for m in MOVES:
            dx,dy=m.value;n=(x+dx,y+dy)
            if n in centres and v.memory[y][x+dx] not in "?#" and v.memory[y+dy][x] not in "?#" and n not in distances:
                distances[n]=distances[x,y]+1;q.append(n)
    scanned=sum(c not in "?FR" for s in v.memory for c in s)
    sites=[(x,y) for letter in "FRB" for y,row in enumerate(grid) for x,c in enumerate(row) if c==letter]
    ds=[{p:d for p,d,_ in wave(grid,[site])} for site in sites];ans=set()
    for a in centres-set(sites):
        if a not in distances:continue
        D=ds[4][a]
        for low,high,dist,margin1,margin2 in ((9,13,28,(5,8),(7,12)),(11,14,38,(3,6),(5,9)),(13,17,48,(2,4),(3,6)),(15,18,58,(0,2),(1,4))):
            if not (low<=min(w//2,h//2) and max(w//2,h//2)<=high and dist<=D<=dist+26):continue
            for i,j in product(range(4),repeat=2):
                if (i<2)==(j<2):continue
                first=ds[i][a];leg=ds[j][sites[i]];end=ds[4][sites[j]]
                if not (4<=first<=min(27,D//2) and first+ds[4][sites[i]]>=D+2 and 4<=leg<=43 and end<=93 and end+leg<=99):continue
                if any(ds[k][a]<4 or ds[k][a]+ds[4][sites[k]]<=D for k in range(4) if k not in (i,j)):continue
                for x,y in product(range(margin1[0],margin1[1]+1),range(margin2[0],margin2[1]+1)):
                    small=first+x;large=first+leg+y
                    if small>=D or large>=min(100,D):continue
                    f,hp=(small,large) if i<2 else (large,small);t=f-v.fuel
                    if (v.last_move is None)!=(t==0):continue
                    if max((scanned-9+4)//5,distances[a],0)<=t<=bound and hp-t//2==v.health:ans.add((a,t))
    return ans

def literal(grid,v,pair,a,t):
    goal=(v.position[0]+v.dx,v.position[1]+v.dy)
    lvl=Level("independent-short-histories",grid,a,goal,v.fuel+t,v.health+t//2)
    frontier=[(Environment(lvl), (None,None), "",True)]
    hits=[];accepted=[];n=0
    for _ in range(t):
        nxt=[]
        for e,old,path,on in frontier:
            if e.status is not Status.RUNNING:continue
            real=w9(e.view,old) if on else -1
            for direction in legal(e.view):
                copy_e=copy(e);copy_e._memory=copy(e._memory);g=step(copy_e,direction);n+=1
                nxt.append((copy_e,g,path+str(direction),on and direction==real))
        frontier=nxt
    for e,old,path,on in frontier:
        if e.status is Status.RUNNING and e.view==v and old==pair:
            hits.append(path)
            if on:accepted.append(path)
    return hits,accepted,n

def main():
    cases=[];stats=Counter()
    for p in sorted((HERE/"pilot").glob("*.json")):
        r=read(p)
        if r["status"]!="measured" or not (1<=len(r["prefix"])<=4) or r["truth"]["state"]!="bounded":continue
        tier=r["tier"];v=restore(r["view"]);old=tuple(r["previous"]);w=len(v.memory[0])
        for item in r["worlds"]:
            flat=item["flat"];grid=tuple(flat[i:i+w] for i in range(0,len(flat),w));kind=("accepted" if item["history"]["matches"] else "rejected")
            if stats[tier+"/"+kind]>=5:continue
            hh=evaluate(flat.encode(),v,old,Footprint(v),4)
            slow=origins_python(grid,v,4)
            assert slow=={(tuple(a),t) for a,t in hh["pairs"]}
            w9hits=[];free=[];tested=0
            for a,t in sorted(slow):
                all_paths,on,n=literal(grid,v,old,a,t);tested+=n
                if all_paths:free.append([list(a),t])
                w9hits.extend([[list(a),t,path] for path in on])
            assert sorted(free)==sorted(hh["free"]) and sorted(w9hits)==sorted(hh["matches"])
            stats[tier+"/"+kind]+=1;stats["maps"]+=1;stats["candidate_origins"]+=len(slow);stats["state_transitions"]+=tested
            cases.append(dict(name=r["name"],sha=item["sha"],tier=tier,mode=kind,tuples=hh["pairs"],literal_free=free,
                              literal_w9=w9hits,transitions=tested))
    assert stats["maps"]>=24 and stats["candidate_origins"]>10
    write(HERE/"history-audit.json",dict(counts=stats,cases=cases));print("independent prefix checks",stats,flush=True)
if __name__=="__main__":main()
