import hashlib
DELTAS=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))

def geometry(grid):
    lines=tuple("".join("#" if c=="#" else "." for c in line) for line in grid)
    candidates=[]
    for _ in range(4):
        candidates+=["\n".join(lines),"\n".join(lines[::-1])]
        lines=tuple(map("".join,zip(*lines[::-1])))
    return hashlib.sha256(min(candidates).encode()).hexdigest()

def replay(r,t,actions):
    g=r["grid"];w=len(g[0]);h=len(g)
    x,y=next((x,y) for y,line in enumerate(g) for x,c in enumerate(line) if c=="A")
    fuel,health=r["fuel"],r["health"];seen=set();first=None;outcome="RUNNING"
    for step,d in enumerate(actions,1):
        assert outcome=="RUNNING"
        dx,dy=DELTAS[int(d)];xx,yy=x+dx,y+dy
        assert 0<=xx<w and 0<=yy<h and g[yy][xx]!="#"
        assert not (dx and dy) or (g[y][xx]!="#" and g[yy][x]!="#")
        x,y=xx,yy;c=g[y][x];fuel=100 if c=="F" else fuel-1;health=100 if c=="R" else health-(step%2==0)
        if c in "FR":
            seen.add(c);first=first or [step,c]
        if c=="B":outcome="SUCCESS"
        elif fuel==0:outcome="EMPTY"
        elif health==0:outcome="BROKEN"
        elif step>=8*w*h:outcome="LIMIT"
    assert [list((x,y)),fuel,health]==t["end"] and outcome==t["outcome"] and first==t["first"]
    assert (len(seen)==2)==t["both"] and t["steps"]==len(actions)
    return len(actions)

