"""Cross-check site-level achievability against cell-level resource transitions."""
from collections import defaultdict,deque
import json
from shared import HERE,MOVES,make_env,rows,Status
from maze.grid import destination

def bfs(e,forbidden=None):
    grid=e.level.grid;start=e.position
    queue=deque([(start,e.fuel,e.health,e.steps%2,0)])
    visited=defaultdict(list);adj={}
    while queue:
        u,f,h,phase,depth=queue.popleft()
        if u==e.level.goal:return depth
        key=(u,phase)
        if any(a>=f and b>=h for a,b in visited[key]):continue
        visited[key]=[(a,b) for a,b in visited[key] if a>f or b>h]+[(f,h)]
        if u not in adj:adj[u]=[v for m in MOVES if (v:=destination(grid,u,m)) is not None]
        for v in adj[u]:
            x,y=v;c=grid[y][x]
            if c==forbidden:continue
            nf=100 if c=="F" else f-1;nh=100 if c=="R" else h-phase
            if min(nf,nh)>0 or v==e.level.goal:queue.append((v,nf,nh,1-phase,depth+1))
    return None

def main():
    target=json.loads((HERE/"first-service-oracle.json").read_bytes())
    checked=[]
    for bank in ("fit","pick"):
        rr,ledger=rows(bank);maps={r["name"]:r for r in rr}
        for r in target:
            if r["bank"]!=bank or r["status"]=="SUCCESS" or r["had_both"]:continue
            row=maps[r["name"]];env=make_env(row);a=ledger[row["geometry"]]["actions"]
            for i in a[:r["step"]]:env.step(MOVES[int(i)])
            exact=bfs(env)
            assert exact==r["optimum"],(exact,r)
            checked.append(dict(bank=bank,geometry=row["geometry"],step=r["step"],cell_bfs=exact))
    (HERE/"ceiling-crosscheck.json").write_text(json.dumps(checked,indent=2))
    print("cell-level oracle checks",len(checked))

if __name__=="__main__":main()
