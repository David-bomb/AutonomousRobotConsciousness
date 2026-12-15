"""Physically realize alternate start positions on the same hidden training map and snapshot."""
from collections import deque,Counter
import json
from banks import HERE,bank,save
from runtime_local import MOVES,previous,eligible
from collect import environment,Teacher
from maze.grid import destination,wave
from maze.environment import Status
from history import evidence,TIERS
def true_witness(grid,start,stock,tier,goal):
    w=len(grid[0]);cols={k:[(x,y) for y,row in enumerate(grid) for x,c in enumerate(row) if c==k] for k in "FR"}
    def ds(p):return {q:d for q,d,_ in wave(grid,[p])}
    dd=ds(start);db=ds(goal);direct=dd[goal];half=TIERS[int(tier[1])-1];_,_,dl,m1l,m1h,m2l,m2h=half
    if not(dl<=direct<=dl+26 and max(stock)<direct and stock[0]!=stock[1]):return None
    small=min(stock);large=max(stock);first="F" if stock[0]<stock[1] else "R";other="R" if first=="F" else "F"
    for s in cols[first]:
        d=dd[s];m1=small-d
        if not 4<=d<=min(27,direct//2) or not m1l<=m1<=m1h or d+db[s]<direct+2:continue
        ff=ds(s)
        for r in cols[other]:
            leg=ff[r];m2=large-d-leg
            if not 4<=leg<=43 or not m2l<=m2<=m2h or leg+db[r]>99 or db[r]>93:continue
            distractors=[q for q in cols[first]+cols[other] if q not in (s,r)]
            if all(dd[q]>=4 and dd[q]+db[q]>direct for q in distractors):
                return dict(first_site=s,second_site=r,direct=direct,m1=m1,m2=m2)
    return None
def reverse_walks(v,phase=False):
    mem=v.memory;w=len(mem[0]);h=len(mem);curr=v.position
    dx,dy=v.last_move.value;old=curr[0]-dx,curr[1]-dy
    cells=[(x,y) for y,row in enumerate(mem) for x,c in enumerate(row) if c not in "?FR"]
    index={p:i for i,p in enumerate(cells)};full=(1<<len(cells))-1
    masks={}
    for x,y in cells:
        if mem[y][x]!="." or not (0<x<w-1 and 0<y<h-1):continue
        wd=[(x+i,y+j) for i in (-1,0,1) for j in (-1,0,1)]
        if any(mem[yy][xx]=="?" for xx,yy in wd):continue
        masks[x,y]=sum(1<<index[k] for k in wd if k in index)
    if old not in masks or curr not in masks:return
    last=MOVES.index(v.last_move)
    todo=deque([(old,masks[old]|masks[curr],(last,))]);seen=set();found=set()
    while todo and len(seen)<(30000 if phase else 9000):
        p,mask,path=todo.popleft();state=(p,mask,len(path)%2) if phase else (p,mask)
        if state in seen:continue
        seen.add(state)
        endpoint=(p,len(path)%2) if phase else p
        if mask==full and endpoint not in found:
            yield p,path;found.add(endpoint)
        for a,m in enumerate(MOVES):
            q=destination(mem,p,m)
            if q in masks:
                inv=(2,3,0,1,6,7,4,5)[a]
                todo.append((q,mask|masks[q],(inv,)+path))
def counterexamples():
    rows={r["geometry"]:r for r in bank("cal")};recs=[json.loads(l) for l in (HERE/"cal-prefixes.jsonl").read_bytes().splitlines()]
    examples=[];stats=Counter()
    for rec in recs:
        r=rows[rec["geometry"]];e=environment(r);hist=(None,None)
        checkpoints=set(n for n,acts in rec["labels"] if n>=4 and n%4==0)
        for step,a in enumerate(rec["seq"]):
            v=e.view
            if step in checkpoints:
                stats["snapshots"]+=1;found=False
                for s,path in reverse_walks(v):
                    if s==e.level.start:continue
                    stock=[v.fuel+len(path),v.health+len(path)//2]
                    certificate=true_witness(e.level.grid,s,stock,r["tier"],e.level.goal)
                    if not certificate:continue
                    grid=[list(row.replace("A",".")) for row in r["grid"]];grid[s[1]][s[0]]="A"
                    alt=dict(r,grid=["".join(row) for row in grid],fuel=stock[0],health=stock[1]);other=environment(alt)
                    h=(None,None)
                    for ai in path:
                        h=previous(other.view);other.step(MOVES[ai])
                    assert other.status==Status.RUNNING and other.view==v and h==hist and not other.refuels and not other.repairs
                    found=True;stats["different_time"]+=len(path)!=step;stats["different_parity"]+=len(path)%2!=step%2
                    stats["different_small_kind"]+=(stock[0]<stock[1])!=(r["fuel"]<r["health"])
                    examples.append(dict(geometry=r["geometry"],tier=r["tier"],real_start=e.level.start,real_t=step,
                        real_stock=[r["fuel"],r["health"]],real_actions=rec["seq"][:step],alternate_start=s,alternate_t=len(path),
                        alternate_stock=stock,alternate_actions=path,certificate=certificate,previous=hist))
                    break
                stats["with_verified_alternative"]+=found
            hist=previous(v);e.step(MOVES[a])
    save(HERE/"ambiguity.json",dict(counts=dict(stats),examples=examples));print(dict(stats),flush=True)
def parity():
    rows={r["geometry"]:r for r in bank("cal")};recs=[json.loads(l) for l in (HERE/"cal-prefixes.jsonl").read_bytes().splitlines()]
    total=Counter();examples=[]
    for rec in recs:
        e=environment(rows[rec["geometry"]]);tt=Teacher(e.level);labels=dict(rec["labels"])
        for step,a in enumerate(rec["seq"]):
            if step in labels:
                e.steps+=1;other=tt.scores(e);e.steps-=1
                actual=labels[step];v1=[d<10**7 for d in actual];v2=[d<10**7 for d in other]
                o1=[d==min(actual) and ok for d,ok in zip(actual,v1)];o2=[d==min(other) and ok for d,ok in zip(other,v2)]
                total.update(steps=1,viable_action_set_changes=int(v1!=v2),optimal_action_set_changes=int(o1!=o2),
                             parent_action_viability_changes=int(v1[a]!=v2[a]),state_viability_changes=int(any(v1)!=any(v2)))
                if v1!=v2 and len(examples)<25:examples.append(dict(geometry=rec["geometry"],step=step,own=a,actual=actual,flipped=other.tolist()))
            e.step(MOVES[a])
    save(HERE/"parity.json",dict(counts={k:int(v) for k,v in total.items()},examples=examples));print(total,flush=True)
if __name__=="__main__":parity();counterexamples()
