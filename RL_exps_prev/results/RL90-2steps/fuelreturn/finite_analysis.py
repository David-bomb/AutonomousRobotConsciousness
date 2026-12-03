"""Training-only feasibility of completing a trip through a fuel station without repair."""
from collections import deque,Counter
import json
from runtime import HERE,MOVES,bank,env_for,save
from analysis_support import ledger
from maze.grid import destination

def shortest(row,start,fuel,health,t,has_f=False):
    grid=row['grid'];budget=2*health-t%2
    queue=deque([(start,fuel,0,has_f)]);best={}
    while queue:
        p,stock,n,seen=queue.popleft()
        if n>=budget or stock<=0 or best.get((p,seen),-1)>=stock:continue
        best[p,seen]=stock
        for m in MOVES:
            q=destination(grid,p,m)
            if q is None:continue
            c=grid[q[1]][q[0]]
            if c=='R':continue
            if c=='B':
                if seen:return n+1
                continue
            queue.append((q,100 if c=='F' else stock-1,n+1,seen or c=='F'))
    return None
def main():
    rows={r['name']:r for r in bank('fit')};records=[]
    for z in ledger('control-fit.jsonl'):
        row=rows[z['name']];s=z['results'][0];env=env_for(row)
        n=shortest(row,env.position,env.fuel,env.health,0)
        first_f=s['first_f'];first=s['first_r'] is None or first_f is not None and first_f<s['first_r']
        after=None
        if first and first_f is not None:
            for a in s['actions'][:first_f]:env.step(MOVES[int(a)])
            after=shortest(row,env.position,env.fuel,env.health,env.steps,True)
        records.append(dict(name=z['name'],feasible_from_A=n,control_outcome=s['outcome'],at_first_F=after,
            actual_F_first=first and first_f is not None,actual_R=s['first_r']))
    save(HERE/'F-without-R-train.json',records)
    print('no repair feasible from start',sum(r['feasible_from_A'] is not None for r in records),
          'control failures among feasible',sum(r['feasible_from_A'] is not None and r['control_outcome']!='SUCCESS' for r in records),
          'possible from first observed F',sum(r['at_first_F'] is not None for r in records))
if __name__=='__main__':main()
