"""Check measured ledgers without importing the maze Environment or its movement code."""
from collections import Counter
from hashlib import sha256
import json,os
from pathlib import Path

HERE=Path(__file__).resolve().parent
installed=HERE.parents[2]
ROOT=Path(os.environ.get("DIPLOM_ROOT",installed if (installed/"maze/environment.py").is_file() else "C:/Users/David/University/Diplom"))
DELTAS=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))

def reconstruct(row,actions):
    grid=row['grid'];w,h=len(grid[0]),len(grid)
    xy=[(x,y) for y,line in enumerate(grid) for x,ch in enumerate(line) if ch=='A']
    if len(xy)!=1:raise ValueError(row['name'])
    x,y=xy[0];fuel,health=row['fuel'],row['health'];f=r=0;status='RUNNING'
    open_at=lambda X,Y:0<=X<w and 0<=Y<h and grid[Y][X]!='#'
    for step,letter in enumerate(actions,1):
        if status!='RUNNING':raise ValueError((row['name'],'extra step',step))
        dx,dy=DELTAS[int(letter)];fuel-=1
        if step%2==0:health-=1
        if open_at(x+dx,y+dy) and (not dx or not dy or open_at(x+dx,y) and open_at(x,y+dy)):
            x+=dx;y+=dy
            if grid[y][x]=='F':fuel=100;f+=1
            elif grid[y][x]=='R':health=100;r+=1
        if grid[y][x]=='B':status='SUCCESS'
        elif fuel==0:status='EMPTY'
        elif health==0:status='BROKEN'
        elif step>=8*w*h:status='LIMIT'
    if status=='RUNNING':raise ValueError((row['name'],'truncated'))
    return (status,len(actions),f,r,[x,y],[fuel,health])

def main():
    bank={row['name']:row for split in ('train','dev') for row in map(json.loads,
          (ROOT/'results/E-0016/data'/(split+'.jsonl')).read_bytes().splitlines())}
    verified={};unique={}
    for ledger in sorted(HERE.glob('*.jsonl')):
        counts=Counter()
        for line in ledger.read_bytes().splitlines():
            rec=json.loads(line);row=bank[rec['name']]
            if rec['geometry']!=row['geometry']:raise ValueError(('geometry',row['name']))
            for result in rec['results']:
                key=rec['name'],result['actions']
                if key not in unique:unique[key]=reconstruct(row,key[1])
                expected=tuple(result[k] for k in ['outcome','steps','refuels','repairs','xy','stocks'])
                if unique[key]!=expected:raise ValueError((ledger.name,rec['name'],expected,unique[key]))
                counts["episodes"]+=1;counts["steps"]+=len(key[1]);counts[result['outcome']]+=1
        verified[ledger.name]=dict(sha256=sha256(ledger.read_bytes()).hexdigest(),**counts)
    receipt=dict(method='independent eight-move replay; fuel every action; health on physical even steps, replenish then terminal',
                 unique_physical_trajectories=len(unique),all_recorded_episodes=sum(s['episodes'] for s in verified.values()),
                 all_recorded_steps=sum(s['steps'] for s in verified.values()),ledgers=verified)
    (HERE/'physics-recheck.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print({k:v for k,v in receipt.items() if k!='ledgers'})
if __name__=='__main__':main()
