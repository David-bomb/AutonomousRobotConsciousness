"""Native W9 training trips, including earlier physically recorded original-stock W9 trajectories."""
from argparse import ArgumentParser
from collections import Counter
import hashlib,json,zipfile
from common import HERE,DIP,RUN,env,write,read,q9,step,snapshot,eligible,MOVES,Status,destination

def episode(row,archived=None):
    e=env(row);pair=(None,None);acts=[];states=[];visited={};services=[]
    while e.status is Status.RUNNING:
        v=e.view
        if archived is None:a=int(q9(v,pair).argmax())
        else:a=int(archived['actions'][e.steps])
        if eligible(v):
            key=(v,pair)
            if key in visited:states[visited[key]]['occurrences']+=1
            else:
                optimal=[];r=e._lengths['F']
                for i,m in enumerate(MOVES):
                    z=destination(e.level.grid,e.position,m)
                    if z is not None and r.get(z)==v.fuel_distance-1:optimal.append(i)
                assert optimal
                visited[key]=len(states);states.append(dict(step=e.steps,view=snapshot(v),previous=pair,wave9=a,truth=optimal,occurrences=1))
        acts.append(str(a));pair=step(e,a);x,y=e.position
        if e.level.grid[y][x] in 'FR':services.append([e.steps,e.level.grid[y][x]])
    actions=''.join(acts)
    if archived:assert archived['actions']==actions and archived['outcome']==e.status.name
    return dict(name=row['name'],geometry=row['geometry'],tier=row['tier'],row=row,actions=actions,
                outcome=e.status.name,end=[e.position,e.fuel,e.health],first=services[:1],states=states)

def main():
    parser=ArgumentParser();parser.add_argument('--new',type=int,default=300);arg=parser.parse_args();dest=HERE/'train'
    old=RUN/'resource/budget-returns/raw.zip';cases=[]
    with zipfile.ZipFile(old) as z:
        for line in z.read('fit-maps.jsonl').splitlines():
            row=json.loads(line);r=json.loads(z.read('fit/'+row['name']+'.json'))
            if r['budgets']:
                b=r['budgets'][0];cases.append((row,b['trips'][str(b['base'])]))
    source=DIP/'results/E-0016/sequence/spatial/large.jsonl'
    with source.open('rb') as f:pool=[json.loads(l) for i,l in enumerate(f) if 4200<=i<8000]
    pool.sort(key=lambda r:hashlib.sha256(('geodesic-panel-v1:'+r['geometry']).encode()).digest())
    cases.extend((r,None) for r in pool[:arg.new]);assert len(cases)==len({r['geometry'] for r,_ in cases})
    write(HERE/'train-order.json',[[r['name'],r['geometry'],bool(a)] for r,a in cases])
    for i,(r,a) in enumerate(cases):
        p=dest/(r['name']+'.json')
        if not p.exists():write(p,episode(r,a))
        if (i+1)%25==0:print('train',i+1,flush=True)
if __name__=='__main__':main()
