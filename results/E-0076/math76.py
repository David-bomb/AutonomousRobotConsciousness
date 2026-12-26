"""Arithmetic checks on hand-built observation sequences. No native episodes or banks."""
import dataclasses
from pathlib import Path
from common76 import BlindView,HERE,MOVES,RUN,save
from inverse76 import action,infer,phase2,predict
from maze.grid import cell,destination


def visibility(grid,walk):
    h,w=len(grid),len(grid[0]);m=[[ch if ch in "FR" else "?" for ch in row] for row in grid]
    for x,y in walk:
        for j in range(max(0,y-1),min(h,y+2)):
            for i in range(max(0,x-1),min(w,x+2)):m[j][i]=grid[j][i]
    return tuple("".join(row) for row in m)


def view(grid,walk,goal,last,moved):
    x,y=walk[-1];mem=visibility(grid,walk)
    window=tuple("".join(cell(grid,x+dx,y+dy) for dx in (-1,0,1)) for dy in (-1,0,1))
    return BlindView(mem,window,(x,y),goal[0]-x,goal[1]-y,None,None,last,moved)


def reference(v):
    x,y=v.position;g=x+v.dx,y+v.dy;choices=[]
    for i,move in enumerate(MOVES):
        d=destination(v.memory,v.position,move)
        if d is None:continue
        if d==g:return i
        unseen=sum(v.memory[j][u]=="?" for j in range(max(0,d[1]-1),min(len(v.memory),d[1]+2))
                   for u in range(max(0,d[0]-1),min(len(v.memory[0]),d[0]+2)))
        def dist(p):return max(abs(p[0]-g[0]),abs(p[1]-g[1]))
        back=v.last_move is not None and v.moved and move.value==tuple(-k for k in v.last_move.value)
        choices.append((4*(dist(v.position)-dist(d))+3*unseen+int(v.memory[d[1]][d[0]] in "FR")-2*bool(back),-i))
    return -max(choices)[1] if choices else 0


def example(grid,start,goal,steps):
    walk=[start];last=None;moved=None;log=[];crossed=False
    for t in range(steps):
        v=view(grid,walk,goal,last,moved);assert not crossed or phase2(v)
        crossed|=phase2(v);a=reference(v);assert a==action(v)==action(dataclasses.replace(v,fuel_distance=123,repair_distance=0))
        data=infer(v);d=predict(data,"replay");s=start[1]*len(grid[0])+start[0]
        assert s in d["idx"];eq=data[0][s];assert eq[2] or eq[3]
        reduced=infer(v,cap=0,ticks=0);u=predict(reduced,"replay")
        assert u["uncertain"]==len(u["idx"]) and s in u["idx"]
        log.append(dict(t=t,phase2=phase2(v),candidates=int(data[1][3]),remaining=len(d["idx"]),
            unresolved=d["uncertain"],true_last_mask=int(eq[4]),action=a,moved=v.moved))
        if crossed and t%3==0:
            # Arbitrary suffix can depart from the prefix program.
            available=[j for j,m in enumerate(MOVES) if destination(v.memory,v.position,m) is not None]
            if available:a=available[-1]
        last=MOVES[a];dest=destination(grid,v.position,last);moved=dest is not None
        if dest==goal:break
        walk.append(dest if moved else walk[-1])
    return log


if __name__=="__main__":
    out=RUN/"P-M";out.mkdir(parents=True,exist_ok=False)
    grid=("###########","###########","#..F..R..B#","###########","###########")
    corridor=example(grid,(2,2),(9,2),22)
    isolated=example(("#####","#.#B#","#####"),(1,1),(3,1),6)
    nearby=example(("#####","#.B##","#####"),(1,1),(2,1),4)
    assert any(r["phase2"] for r in corridor) and any(r["remaining"]<r["candidates"] for r in corridor)
    assert any(not r["moved"] and r["t"]>0 for r in isolated) and len(nearby)==1
    save(out/"result.json",dict(corridor=corridor,isolated=isolated,nearby=nearby,agree=True));print("P-M OK")
