"""Independent lattice physics, windows and past readings for every saved imagined action."""
import argparse,hashlib,json
from collections import Counter,deque
from core import HERE,MOVES,Observation,decide,native,unpack,save
from check_actual import DIRS,advance
def fields(grid,w):
    edges={}
    for i,t in enumerate(grid):
        if t=='#':continue
        x,y=i%w,i//w;edges[i]=[]
        for dx,dy in DIRS:
            j=x+dx+(y+dy)*w
            if 0<=x+dx<w and 0<=y+dy<len(grid)//w and grid[j]!='#' and (not dx or not dy or (grid[i+dx]!='#' and grid[i+w*dy]!='#')):
                edges[i].append(j)
    def bfs(s):
        d={i:0 for i,t in enumerate(grid) if t==s};q=deque(d)
        while q:
            i=q.popleft()
            for j in edges[i]:
                if j not in d:d[j]=d[i]+1;q.append(j)
        return d
    return bfs('F'),bfs('R')
def local(grid,w,p,mem):
    x,y=p%w,p//w;window=[]
    for yy in range(y-1,y+2):
        line=[]
        for xx in range(x-1,x+2):
            if 0<=xx<w and 0<=yy<len(grid)//w:
                q=xx+yy*w;line.append(grid[q]);mem[q]=grid[q]
            else:line.append('#')
        window.append(''.join(line))
    return tuple(window)
def audit(folder):
    cases={c['id']:c for c in json.loads((HERE/'public.json').read_bytes())};counts=Counter();term=Counter();drop=Counter();latencies=[]
    for path in sorted((HERE/folder).glob('*.json')):
        r=json.loads(path.read_bytes());c=cases[r['id']];v,pair=unpack(c['obs']);w=len(v.memory[0]);h=len(v.memory);p0=v.position[0]+v.position[1]*w
        check_w9=int(hashlib.sha256(('audit'+r['id']).encode()).hexdigest()[:8],16)%17==0
        if check_w9:counts['w9_rechecked_branches']+=1
        latencies.append(r['seconds'])
        for world in r['worlds']:
            g=world['flat'];assert hashlib.sha256(g.encode()).hexdigest()==world['geometry']
            goal=g.index('B');df,dr=fields(g,w)
            assert all(a=='?' or a==b for a,b in zip(''.join(v.memory),g)) and (df[p0],dr[p0])==(v.fuel_distance,v.repair_distance)
            dx,dy=v.last_move.value if v.moved else (0,0);prev=p0-dx-dy*w
            assert all(d is None or d==test for d,test in zip(pair,(df[prev],dr[prev])))
            handle=native().open_tail(g.encode(),w,h)
            try:
                assert [(t['phase'],t['first']) for t in world['traces']]==[(ph,a) for ph in (0,1) for a in (c['own'],c['alternative'])]
                for tr in world['traces']:
                    p=p0;f=v.fuel;hp=v.health;n=tr['phase'];prior=pair;last=v.last_move;moved=v.moved;status='RUNNING';mem=list(''.join(v.memory));aa=bytes.fromhex(tr['actions'])
                    assert aa[0]==tr['first'];i=0
                    for t in range(1,25):
                        if status=='RUNNING':
                            a=aa[t-1]
                            if check_w9:
                                window=local(g,w,p,mem);memory=tuple(''.join(mem[y*w:(y+1)*w]) for y in range(h))
                                obs=Observation(memory,window,(p%w,p//w),goal%w-p%w,goal//w-p//w,df[p],dr[p],f,hp,last,moved)
                                if t>1:
                                    assert decide(obs,prior)==a;counts['recomputed_w9_commands']+=1
                            prior=(df[p],dr[p]);old=p;p,f,hp,n,status=advance(g,w,p,f,hp,n,a,goal);moved=p!=old;last=MOVES[a];i+=1
                            counts['physical_actions']+=1
                        if t in (1,8,16,24):
                            k=(1,8,16,24).index(t);assert tr['observed'][k]==status
                            ok=status=='SUCCESS' or (status=='RUNNING' and native().tail(handle,p,f,hp,n%2))
                            assert int(bool(ok))==tr['tail'][k]
                            term[f'{t}:{status}']+=1
                    assert i==len(aa);key='own' if tr['first']==c['own'] else 'alternative'
                    drop[f'{key}:{tr["tail"][0]}->{tr["tail"][-1]}']+=1;counts['paths']+=1
            finally:native().close_tail(handle)
            counts['worlds']+=1
        counts['interventions']+=1
    import numpy as np
    data=dict(counts=counts,terminal_at_horizon=term,loss_of_viability=drop,seconds=dict(sum=sum(latencies),quantiles=np.quantile(latencies,[0,.25,.5,.75,.95,1]).tolist()))
    save(HERE/(folder+'-audit.json'),data);print(data,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',choices=['pilot','predictions','world-count']);audit(p.parse_args().folder)
