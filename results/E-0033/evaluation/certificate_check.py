"""Exhaustive completions for small synthetic observations, without an environment."""
import ctypes
import hashlib
import json
from collections import Counter, deque
from itertools import product
from pathlib import Path

arm=Path(__file__).resolve().parents[1]
build=json.loads((arm/"evaluation/native-build.json").read_bytes())
assert build["match"] and build["rebuilt"]==hashlib.sha256((arm/"cert.dll").read_bytes()).hexdigest()
native=ctypes.CDLL(str(arm/"cert.dll")).certificate
ip=ctypes.POINTER(ctypes.c_int)
native.argtypes=[ctypes.c_char_p]+[ctypes.c_int]*10+[ip]*3
native.restype=None
dirs=[(0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1)]
p=(1,2)
infty=100000000

def cells(lines):
    return {(x,y):c for y,row in enumerate(lines) for x,c in enumerate(row)}

def neighbours(board,q):
    x,y=q
    for dx,dy in dirs:
        n=x+dx,y+dy
        if all(board.get(t,"#")!="#" for t in (n,(x+dx,y),(x,y+dy))):
            yield n

def distance(board, sources):
    d={q:0 for q in sources}
    todo=deque(sources)
    while todo:
        now=todo.popleft()
        for n in neighbours(board,now):
            if n not in d:
                d[n]=d[now]+1
                todo.append(n)
    return d

templates=[
    ("..??F.","...?#R","...??B","...?.F","..??.."),
    ("#..??F","...?#R","...#?B","#..?.F","#..?#."),
    ("F#..??","##.??B","...??.","...?.#","..#?.R"),
    ("...??F","...?#.","...??B","...?.#","..??.."),
    ("..R?..","...?#.","F..??B","...?.#","..??.."),
]
counts=Counter()
for rows in templates:
    board=cells(rows)
    unknown=[q for q,c in board.items() if c=="?"]
    sites=[[q for q,c in board.items() if c==k] for k in "FR"]
    b=next(q for q,c in board.items() if c=="B")
    moves=list(neighbours(board,p))
    readings={}
    for states in product(".#",repeat=len(unknown)):
        real=dict(board)
        real.update(zip(unknown,states))
        lengths=[distance(real,s) for s in sites]
        r=tuple(d.get(p,-1) for d in lengths)
        table=readings.setdefault(r,{})
        counts["completions"]+=1
        for n in moves:
            for k,d in enumerate(lengths):
                if r[k]>0:
                    table.setdefault((n,k),set()).add(d.get(n,infty)==r[k]-1)
    for (f,r),truth in readings.items():
        counts["distinct_readings_per_template"]+=1
        out=(ctypes.c_int*64)()
        addr=(ctypes.c_int*16)()
        num=(ctypes.c_int*2)()
        native("".join(rows).encode(),len(rows[0]),len(rows),*p,*b,*sites[0][0],f,r,out,addr,num)
        for (n,k),values in truth.items():
            a=dirs.index((n[0]-p[0],n[1]-p[1]))
            offset=(2*a+k)*4
            lower,upper,state,nodes=out[offset:offset+4]
            assert 0<=nodes<=16
            counts[("NO","MAYBE","EXISTS","WITNESS")[state+1]]+=1
            if state==-1:
                assert values=={False}
                counts["search_only_exclusions"]+=int(lower<=(f,r)[k])
            if state==1:
                assert True in values
            if state==2:
                assert values=={True}
            counts["mixed_truth"]+=int(len(values)==2)
result={"templates":len(templates),"counts":counts,"dll":build["published"]}
with (arm/"evaluation/certificate-check-v2.json").open("x",encoding="utf-8") as file:
    json.dump(result,file,indent=2)
print(result)
