"""Independently execute a registered prefix and check every observed cut with the actual native inverse."""
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from check_counterexamples import ROOT,HERE,Environment,Level,BlindView
from maze.interface import Move

BR=HERE.parent
MOVES=tuple(Move)
OFF=tuple(m.value for m in MOVES)
def prefix(v):
    x,y=v.position
    h,w=len(v.memory),len(v.memory[0])
    goal=x+v.dx,y+v.dy
    options=[]
    for a,(dx,dy) in enumerate(OFF):
        if "#" in (v.window[1+dy][1+dx],v.window[1][1+dx],v.window[1+dy][1]):
            continue
        dest=x+dx,y+dy
        if dest==goal:
            return a
        nx,ny=dest
        new=sum(v.memory[j][i]=="?" for j in range(max(ny-1,0),min(ny+2,h)) for i in range(max(nx-1,0),min(nx+2,w)))
        progress=max(abs(v.dx),abs(v.dy))-max(abs(goal[0]-nx),abs(goal[1]-ny))
        reverse=bool(v.moved and v.last_move and v.last_move.value==(-dx,-dy))
        score=4*progress+3*new+int(v.window[1+dy][1+dx] in "FR")-2*reverse
        options.append((-score,a))
    return min(options)[1] if options else 0
def native():
    dll=C.CDLL(str(BR/"prefix76.dll"))
    ai=C.c_int
    arr=np.ctypeslib.ndpointer(np.int32,flags="C_CONTIGUOUS")
    dll.p76_action.argtypes=[C.c_char_p]+[ai]*6
    dll.p76_action.restype=ai
    dll.p76_inverse.argtypes=[C.c_char_p]+[ai]*8+[arr,arr]
    dll.p76_inverse.restype=ai
    return dll
def check(dll,e,actual):
    v=BlindView.observe(e.view)
    mem="".join(v.memory).encode()
    h,w=len(v.memory),len(v.memory[0])
    x,y=v.position
    inputs=[mem,w,h,y*w+x,(y+v.dy)*w+x+v.dx,-1 if v.last_move is None else MOVES.index(v.last_move),
            -1 if v.moved is None else int(v.moved)]
    table=np.zeros((w*h,9),np.int32)
    info=np.zeros(5,np.int32)
    rc=dll.p76_inverse(*inputs,48,32,table,info)
    assert rc==0
    s=actual[1]*w+actual[0]
    assert table[s,0] and (table[s,2] or table[s,3]),(e.steps,v.position,table[s],info)
    assert dll.p76_action(*inputs)==prefix(v)
    assert int(info[0])==int(sum(c in ".#B" for c in mem.decode())>=18)
    rank=sorted(np.flatnonzero(table[:,0]),key=lambda j:(-int(table[j,1]),j)).index(s)
    return dict(steps=e.steps,phase=int(info[0]),compatible=int(table[s,2]),unresolved=int(table[s,3]),initial_centres=int(info[3]),rank=rank)
def main():
    dll=native()
    lane="A"+"F"*36+"B"
    e=Environment(Level.parse("synthetic\n100 100\n"+lane))
    cap_ticks=[]
    for i in range(35):
        cap_ticks.append(check(dll,e,(0,0)))
        if i<34:
            a=prefix(BlindView.observe(e.view))
            assert MOVES[a] is Move.EAST
            e.step(MOVES[a])
    assert cap_ticks[-1]["phase"]==0 and cap_ticks[-1]["rank"]==0 and cap_ticks[-1]["unresolved"]==1
    grid=["."*27,".A"+"."*25,"."*26+"B"]
    e=Environment(Level.parse("\n".join(["synthetic","100 100",*grid])))
    cap_starts=[]
    while True:
        r=check(dll,e,(1,1))
        cap_starts.append(r)
        if r["phase"]:
            break
        assert e.steps<20
        e.step(MOVES[prefix(BlindView.observe(e.view))])
    first_switch=e.steps
    def step(move):
        e.step(move)
        cap_starts.append(check(dll,e,(1,1)))
    while e.position[1]!=1:
        step(Move.NORTH if e.position[1]>1 else Move.SOUTH)
    while e.position[0]<25:
        step(Move.EAST)
    while e.position[0]>2:
        step(Move.WEST)
    assert cap_starts[-1]["rank"]>=48 and cap_starts[-1]["unresolved"]==1 and cap_starts[-1]["phase"]==1
    result=dict(cap32=cap_ticks,cap48=cap_starts,first_switch=first_switch,
                true_start_preserved_at_all=len(cap_ticks)+len(cap_starts),
                dll_sha256=sha256((BR/"prefix76.dll").read_bytes()).hexdigest(),
                cpp_sha256=sha256((BR/"prefix76.cpp").read_bytes()).hexdigest())
    with (HERE/"F76-P.json").open("x",encoding="utf-8") as file:
        json.dump(result,file,indent=2)
    print("cuts",result["true_start_preserved_at_all"],"tick",cap_ticks[-1],"start",cap_starts[-1])
if __name__=="__main__":
    main()
