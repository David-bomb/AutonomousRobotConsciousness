"""Registered finite-graph checks, including independent full heading-state distances."""
import heapq
import itertools
import json
from pathlib import Path
import traceback
from dataclasses import replace
from policy_impl import BlindView,HERE,MOVES,np
from rank import Field,locate

def reference(memory, goal, penalty):
    w=len(memory[0]); n=w*len(memory)
    def cell(x,y):
        return memory[y][x] if 0<=x<w and 0<=y<len(memory) else "#"
    graph=[[] for _ in range(9*n+1)]
    sink=9*n
    for p in range(n):
        x,y=p%w,p//w
        if cell(x,y) in "#?": continue
        neighbors=[]
        for i,m in enumerate(MOVES):
            dx,dy=m.value
            if all(cell(xx,yy) not in "#?" for xx,yy in ((x+dx,y+dy),(x+dx,y),(x,y+dy))):
                neighbors.append((i,(y+dy)*w+x+dx))
        opening=any(cell(x+dx,y+dy)=="?" for dx,dy in itertools.product(range(-1,2),repeat=2))
        stations={q for i,q in neighbors if cell(q%w,q//w) in "FR"}
        for h in range(9):
            old=p*9+h
            if p==goal or opening:
                cost=1 if p==goal else 5+max(abs(x-goal%w),abs(y-goal//w))
                graph[sink].append((cost,old))
            prev=None
            if h<8:
                dx,dy=MOVES[h].value
                if 0<=x-dx<w and 0<=y-dy<len(memory): prev=(y-dy)*w+x-dx
            for i,q in neighbors:
                expensive=bool(stations and cell(x,y) not in "FR" and q not in stations and prev not in stations)
                graph[q*9+i].append((1+penalty*expensive,old))
    dist=[float("inf")]*len(graph); dist[sink]=0; heap=[(0,sink)]
    while heap:
        val,p=heapq.heappop(heap)
        if val!=dist[p]:continue
        for price,q in graph[p]:
            if val+price<dist[q]:
                dist[q]=val+price
                heapq.heappush(heap,(dist[q],q))
    return np.array(dist[:-1]).reshape(n,9)

def compare(memory,goal,penalty):
    f=Field(memory,goal,penalty)
    ref=reference(memory,goal,penalty)
    cases=edges=sources=unreachable=live=0
    for pos in range(len(f.cell)):
        valid=[None]
        for hi,move in enumerate(MOVES):
            dx,dy=move.value
            x,y=pos%f.width-dx,pos//f.width-dy
            if 0<=x<f.width and 0<=y<len(memory) and f.dest[y*f.width+x,hi]==pos:valid.append(hi)
        expected=min(ref[pos,8 if h is None else h] for h in valid)
        assert f.cell[pos]==expected
        for h in valid:
            assert f.at(pos,h)==ref[pos,8 if h is None else h]
            for mode in ("D","C"):
                mask,legal,direct,cur,after,exception=f.options(pos,h,mode)
                if np.isfinite(cur) and pos!=goal and not f.reveal[pos]:
                    assert not exception and mask.any()
                if not exception:
                    assert np.array_equal(mask,legal & (direct | ((after<cur) & np.isfinite(cur))))
                if not penalty:
                    assert np.array_equal(mask,f.options(pos,h,"C")[0])
                cases+=1;edges+=int(legal.sum())
                if np.isfinite(cur) and (pos==goal or f.reveal[pos]):sources+=1
                elif np.isfinite(cur):live+=1
                else:unreachable+=1
    return cases,edges,sources,unreachable,live

def main():
    out=HERE/"runs/DP00";out.mkdir(parents=True,exist_ok=False)
    totals=np.zeros(5,dtype=int)
    try:
        for code in range(512):
            cells=["." if code&(1<<i) else "#" for i in range(9)]
            if cells[4]==".":cells[4]="F"
            if cells[8]==".":cells[8]="B"
            memory=tuple("".join(cells[y:y+3]) for y in (0,3,6))
            for penalty in (0,8):totals+=compare(memory,8,penalty)
        spur=("##F###","#....B","######")
        f=Field(spur,11); j=8; station=2
        east,north,south=[next(i for i,m in enumerate(MOVES) if m.name==s) for s in ("EAST","NORTH","SOUTH")]
        values=[f.at(j,east), f.at(station,north), f.at(j,south)]
        assert values[0]>values[1]>values[2]
        assert f.options(j,east,"D")[0][north] and f.options(station,north,"D")[0][south]
        assert not (f.options(j,east,"C")[0][north] and f.options(station,north,"C")[0][south])
        assert f.at(j,None)==values[0]
        v=BlindView(spur,("##F","#..","###"),(2,1),3,0,1,None,MOVES[east],True)
        a=locate(v);b=locate(replace(v,fuel_distance=None,repair_distance=8))
        assert a==b
        assert locate(replace(v,moved=False))[2] is None
        for memory,goal in ((("..","?F"),3),(("F#?","###","..B"),8),(("R.",".B"),3),(("R",".","B"),2)):
            for penalty in (0,8):totals+=compare(memory,goal,penalty)
        diagonal=Field(("..","?F"),3)
        assert 3 not in diagonal.dest[0]
        assert not Field(("RF",".B"),3).reveal.any()
        assert not np.isfinite(Field(("F#B",),2).at(0,None))
        result=dict(masks=512,states_modes=int(totals[0]),physical_successors=int(totals[1]),
                    example=dict(directed=list(map(int,values)),cell=[int(f.cell[j]),int(f.cell[station]),int(f.cell[j])],
                                 north=f.options(j,east,"D")[0].tolist(),south=f.options(station,north,"D")[0].tolist()),
                    sources=int(totals[2]),unreachable=int(totals[3]),live=int(totals[4]),fixed_sensors=True,all_exact=True)
        (out/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(result)
    except BaseException:
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8");raise
if __name__=="__main__":main()

