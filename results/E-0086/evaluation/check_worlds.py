"""Independent static and historical certificate checks. Inputs consist of a public view and a completed world."""
from itertools import product
from reference86 import OFF,address,distances,memory,neighbors,points,require_board,sensors

def window(board,p):
    x,y=p
    return tuple("".join(board[j][i] if 0<=j<len(board) and 0<=i<len(board[0]) else "#"
                         for i in range(x-1,x+2)) for j in range(y-1,y+2))
def static(board,view,target,*,real_start=False):
    require_board(board)
    mem=tuple(view["memory"])
    assert len(board)==len(mem) and all(len(r)==len(s) for r,s in zip(board,mem))
    p=tuple(view["position"])
    goal=(p[0]+view["dx"],p[1]+view["dy"])
    assert board[p[1]][p[0]]!="#" and points(board,"B")==[goal]
    assert set(points(board,"F"))==set(points(mem,"F")) and set(points(board,"R"))==set(points(mem,"R"))
    assert all(c=="?" or c==d for r,s in zip(mem,board) for c,d in zip(r,s))
    assert tuple(view["window"])==window(board,p) and all("?" not in row for row in window(mem,p))
    last=view["last_move"]
    ok=view["moved"]
    if last is None:
        assert ok is None
        if real_start:
            assert memory(board,p)==mem and board[p[1]][p[0]]=="."
    else:
        if isinstance(last,(tuple,list)):
            last=OFF.index(tuple(last))
        dx,dy=OFF[last]
        previous=(p[0]-dx,p[1]-dy) if ok else p
        assert 0<=previous[0]<len(board[0]) and 0<=previous[1]<len(board)
        assert board[previous[1]][previous[0]] not in "#B"
        assert all("?" not in row for row in window(mem,previous))
        moves=dict(neighbors(board,previous))
        assert (ok is True and moves.get(last)==p) or (ok is False and last not in moves)
    assert board[target[1]][target[0]] in "BFR"
    return sensors(board,p),address(board,p,target)

def exact_worlds(view,target,limit=12):
    mem=[list(r) for r in view["memory"]]
    x,y=view["position"]
    gx=x+view["dx"];gy=y+view["dy"]
    assert mem[gy][gx] in "B?"
    mem[gy][gx]="B"
    unknown=points(mem,"?")
    assert len(unknown)<=limit
    for bits in product(".#",repeat=len(unknown)):
        for (u,v),c in zip(unknown,bits):
            mem[v][u]=c
        board=tuple("".join(r) for r in mem)
        yield board,static(board,view,target)

def forced_history(board,origin,start_fuel,start_health,commands):
    """Return all nine fields before and after each forced command, plus status, without running a controller."""
    p=origin
    f,h=start_fuel,start_health
    goal,=points(board,"B")
    known=[list("".join(c if c in "FR" else "?" for c in r)) for r in board]
    fuels=distances(board,points(board,"F"))
    repairs=distances(board,points(board,"R"))
    last=moved=None
    status="RUNNING"
    history=[]
    for tick in range(len(commands)+1):
        for j in range(max(0,p[1]-1),min(len(board),p[1]+2)):
            for i in range(max(0,p[0]-1),min(len(board[0]),p[0]+2)):
                known[j][i]=board[j][i]
        history.append(dict(memory=tuple("".join(r) for r in known),window=window(board,p),position=p,
                            dx=goal[0]-p[0],dy=goal[1]-p[1],fuel_distance=fuels.get(p),repair_distance=repairs.get(p),
                            last_move=last,moved=moved))
        if tick==len(commands) or status!="RUNNING":
            break
        last=commands[tick]
        candidate=dict(neighbors(board,p)).get(last)
        moved=candidate is not None
        f-=1
        h-=(tick+1)%2==0
        if moved:
            p=candidate
            if board[p[1]][p[0]]=="F":
                f=100
            elif board[p[1]][p[0]]=="R":
                h=100
        if p==goal:
            status="SUCCESS"
        elif f==0:
            status="EMPTY"
        elif h==0:
            status="BROKEN"
        elif tick+1>=8*len(board)*len(board[0]):
            status="LIMIT"
    return history,status
