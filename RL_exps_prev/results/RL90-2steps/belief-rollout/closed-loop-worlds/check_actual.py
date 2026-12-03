"""Independent full-start replay of original parent and alternative physical paths."""
import hashlib,json
from collections import Counter
from pathlib import Path
P=Path(__file__).resolve().parent;S=P.parents[1]/'diplom-rl90/survey';D=Path('C:/Users/David/University/Diplom')
DIRS=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
def advance(grid,w,p,f,h,n,move,goal):
    dx,dy=DIRS[move];x=p%w;y=p//w
    def road(i,j):return 0<=i<w and 0<=j<len(grid)//w and grid[j*w+i]!='#'
    moved=road(x+dx,y+dy) and (not(dx and dy) or (road(x+dx,y) and road(x,y+dy)))
    if moved:p+=dx+w*dy
    n+=1;f=100 if moved and grid[p]=='F' else f-1;h=100 if moved and grid[p]=='R' else h-int(n%2==0)
    status='SUCCESS' if p==goal else 'EMPTY' if f==0 else 'BROKEN' if h==0 else 'LIMIT' if n>=8*len(grid) else 'RUNNING'
    return p,f,h,n,status
def replay(r,bb):
    grid=''.join(r['grid']);w=len(r['grid'][0]);g=grid.index('B');p=grid.index('A');f=r['fuel'];h=r['health'];n=0;status='RUNNING'
    for a in bb:
        assert status=='RUNNING';p,f,h,n,status=advance(grid,w,p,f,h,n,a,g)
    assert status!='RUNNING'
    return status
def main():
    records={r['id']:r for split in ('train','held') for r in json.loads((P/f'actual-{split}.json').read_bytes())}
    source=D/'results/E-0016/sequence/spatial/large.jsonl';count=Counter();paths={}
    for i,line in enumerate(source.open(encoding='utf8')):
        if i>=1600:break
        z=json.loads((S/'capacity-causal-data'/f'{i:05}.json').read_bytes())
        if not z['branches']:continue
        r=json.loads(line);base=json.loads((S/'router-trips'/(r['name']+'.0.json')).read_bytes())
        aa=bytes.fromhex(base['actions']);assert replay(r,aa)==z['parent'];count.update(parent_maps=1,parent_ticks=len(aa))
        for j,b in enumerate(z['branches']):
            key=f'{i:04}-{j}';a=records[key];bb=aa[:b['step']]+bytes.fromhex(b['actions'])
            assert replay(r,bb)==a['alternative']==b['outcome'] and z['parent']==a['parent']
            assert len(bb)==b['steps'] and r['geometry']==a['geometry']
            paths[key]=[hashlib.sha256(aa).hexdigest(),hashlib.sha256(bb).hexdigest()]
            count.update(alternatives=1,alternate_ticks=len(bb))
    (P/'real-replay.json').write_text(json.dumps(dict(counts=count,traces=paths),separators=(',',':')));print(count)
if __name__=='__main__':main()
