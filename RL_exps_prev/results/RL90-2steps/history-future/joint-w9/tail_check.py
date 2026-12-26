"""Independent reachability on the physical lattice, without the station-route tail solver."""
import hashlib,json
from collections import defaultdict,deque,Counter
from banks import P,write
DIRS=((0,-1),(1,0),(0,1),(-1,0),(1,-1),(1,1),(-1,1),(-1,-1))
def possible(grid,width,pos,fuel,hp,phase):
    height=len(grid)//width;target=grid.index('B')
    links=[[] for _ in grid]
    for p,symbol in enumerate(grid):
        if symbol=='#':continue
        x,y=p%width,p//width
        for dx,dy in DIRS:
            nx,ny=x+dx,y+dy;q=ny*width+nx
            if not (0<=nx<width and 0<=ny<height) or grid[q]=='#':continue
            if dx and dy and (grid[p+dx]=='#' or grid[p+dy*width]=='#'):continue
            links[p].append(q)
    frontier=deque([(pos,fuel,hp,phase)]);dominance={};visited=0
    while frontier:
        p,f,h,ph=frontier.popleft()
        if p==target:return True,visited
        # A label with at least as much of both reserves at identical cell/phase can follow any suffix.
        k=(p,ph);labels=dominance.get(k,())
        if any(g>=f and j>=h for g,j in labels):continue
        dominance[k]=[(g,j) for g,j in labels if not (g<=f and j<=h)]+[(f,h)];visited+=1
        for q in links[p]:
            if q==target:return True,visited
            F=100 if grid[q]=='F' else f-1;H=100 if grid[q]=='R' else h-int(ph==1)
            if F>0 and H>0:frontier.append((q,F,H,1-ph))
    return False,visited
def main():
    buckets=defaultdict(dict)
    for folder in ('historical','new-scores'):
        for f in sorted((P/folder).glob('*.json')):
            r=json.loads(f.read_bytes());w=len(r['obs']['memory'][0])
            for sha,world in r['prediction']['worlds'].items():
                for tr in world['traces']:
                    for name in ('own','alternative'):
                        bb=tr[name]
                        for k,hr in ((0,1),(2,24)):
                            status,pos,fuel,hp,phase=bb['ends'][k]
                            if status!='RUNNING':continue
                            key=(sha,pos[0]+w*pos[1],fuel,hp,phase)
                            sort=hashlib.sha256(('exact lattice|'+str(key)).encode()).hexdigest()
                            buckets[(hr,bb['tail'][k])].setdefault(sort,(r['id'],world['flat'],w,key))
    result=[];stats=Counter()
    for (hr,label),vals in sorted(buckets.items()):
        for sort,(rid,g,w,key) in sorted(vals.items())[:50]:
            sh,p,f,h,ph=key;ok,expanded=possible(g,w,p,f,h,ph);stats.update(cases=1,expanded=expanded,disagreements=int(ok!=label))
            result.append(dict(id=rid,horizon=hr,world=sh,position=p,fuel=f,health=h,phase=ph,teacher=label,lattice=int(ok),expanded=expanded))
    write(P/'tail-lattice-audit.json',dict(statistics=stats,examples=result,scope='Up to 50 deterministic unique nonterminal endpoints per (H1/H24, teacher false/true) across historical and prospective training. Legal moves with corner rules, two-step degradation, renewed contact, goal priority.'))
    print('independent tail',stats,flush=True)
if __name__=='__main__':main()
