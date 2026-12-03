"""Independent terminal and first-contact replay using table coordinates and raw traces."""
from collections import Counter
from pathlib import Path
import json
from analysis_support import HERE,checksum,ledger
from runtime import bank,save

DELTAS=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
def trip(row,actions):
    grid=row['grid'];w,h=len(grid[0]),len(grid)
    x,y=next((x,y) for y,line in enumerate(grid) for x,c in enumerate(line) if c=='A')
    fuel,health=row['fuel'],row['health'];refuel=repairs=0;first_f=first_r=None;status='RUNNING'
    open_cell=lambda x,y:0<=x<w and 0<=y<h and grid[y][x]!='#'
    for t,c in enumerate(actions,1):
        assert status=='RUNNING'
        dx,dy=DELTAS[int(c)];fuel-=1;health-=int(t%2==0)
        if open_cell(x+dx,y+dy) and (not dx or not dy or open_cell(x+dx,y) and open_cell(x,y+dy)):
            x+=dx;y+=dy;mark=grid[y][x]
            if mark=='F':
                fuel=100;refuel+=1
                if first_f is None:first_f=t
            if mark=='R':
                health=100;repairs+=1
                if first_r is None:first_r=t
        if grid[y][x]=='B':status='SUCCESS'
        elif fuel==0:status='EMPTY'
        elif health==0:status='BROKEN'
        elif t>=8*w*h:status='LIMIT'
    assert status!='RUNNING'
    return status,len(actions),first_f,first_r,refuel,repairs,[x,y],[fuel,health]
def main():
    unique={};files={}
    for split in ('fit','pick','A','B','dev'):
        rows={r['geometry']:r for r in bank(split)}
        for p in HERE.glob('*-'+split+'.jsonl'):
            stats=Counter()
            for item in ledger(p.name):
                row=rows[item['geometry']];assert row['name']==item['name']
                for s in item['results']:
                    k=(item['geometry'],s['actions'])
                    if k not in unique:unique[k]=trip(row,s['actions'])
                    assert unique[k]==tuple(s[j] for j in ('outcome','steps','first_f','first_r','refuels','repairs','xy','stocks')),(p,row['name'])
                    stats['episodes']+=1;stats['steps']+=s['steps'];stats[s['outcome']]+=1
            files[p.name]=dict(sha256=checksum(p),**stats)
    save(HERE/'physics-audit.json',dict(unique=len(unique),episodes=sum(z['episodes'] for z in files.values()),steps=sum(z['steps'] for z in files.values()),files=files))
if __name__=='__main__':main()
