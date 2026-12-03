from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import hashlib,json
from common import HERE,RUN,env,step,q9,Status,read,write,sha
from controller import Controller,CONFIG

def rollout(row,modes,weights):
    e=env(row);ctrl=Controller(weights,'joint-0');routes={};chosen={};pending=list(modes)
    @lru_cache(10000)
    def decisions(v,pair):return ctrl.decisions(v,pair,q9(v,pair),modes)
    while pending:
        leader=pending[0];same=set(pending);actions=[];events=[];services=[];pair=(None,None);e.reset()
        while e.status is Status.RUNNING:
            v=e.view;d=decisions(v,pair);a=d[leader];w9=d['wave9'];same={m for m in same if d[m]==a}
            actions.append(str(a));previous=pair;pair=step(e,a)
            if a!=w9:events.append(dict(step=e.steps,position=v.position,stock=[v.fuel,v.health],gauge=pair,previous=previous,
                wave9=w9,chosen=a,observed_next=[e.view.fuel_distance,e.view.repair_distance]))
            x,y=e.position;s=e.level.grid[y][x]
            if s in 'FR':services.append([e.steps,s])
        path=''.join(actions);key=hashlib.sha256(path.encode()).hexdigest();assert key not in routes and leader in same
        routes[key]=dict(actions=path,outcome=e.status.name,steps=e.steps,end=[e.position,e.fuel,e.health],
            first=services[0] if services else None,both=len({s for _,s in services})==2,events=events)
        for m in same:chosen[m]=key
        pending=[m for m in pending if m not in same]
    return dict(name=row['name'],geometry=row['geometry'],native=[row['fuel'],row['health']],chosen=chosen,routes=routes)

def summary(records,modes):
    counts={};pairs={}
    for m in modes:
        out=Counter();changed=[];first=both=steps=interventions=0
        for r in records:
            b=r['chosen']['wave9'];a=r['chosen'][m];t=r['routes'][a];out[t['outcome']]+=1;first+=bool(t['first']);both+=t['both'];steps+=t['steps']
            interventions+=len(t['events'])
            if a!=b:
                z=r['routes'][b];ix=next(i for i,(x,y) in enumerate(zip(t['actions'],z['actions'])) if x!=y)
                assert t['events'][0]['step']==ix+1
                changed.append(dict(name=r['name'],geometry=r['geometry'],outcome=t['outcome'],baseline=z['outcome'],first=t['events'][0]))
        counts[m]=dict(outcomes=out,changes=changed,interventions=interventions,first=first,both=both,steps=steps)
    for m in modes:
        for k in modes:
            if m==k:continue
            wins=[];losses=[]
            for r in records:
                x,y=(r['routes'][r['chosen'][j]]['outcome']=='SUCCESS' for j in (m,k))
                if x!=y:(wins if y else losses).append(r['name'])
            pairs[m+'/'+k]=dict(wins=wins,losses=losses)
    return dict(modes=counts,pairs=pairs,distinct=sum(len(r['routes']) for r in records),count=len(records))

def main():
    ap=ArgumentParser();ap.add_argument('stage',choices=('pick','hold-1','hold-2'));args=ap.parse_args();stage=args.stage
    if stage=='pick':
        locked=read(HERE/'pick-lock.json');assert all(sha(HERE/k)==s for k,s in locked['files'].items())
        modes=['wave9',*CONFIG]
    else:
        f=read(HERE/'freeze.json');assert all(sha(HERE/k)==s for k,s in f['files'].items())
        assert all(sha(RUN/k)==s for k,s in f['parents'].items());modes=f['qualified']
    weights=read(HERE/'weights.json');bank=HERE/(stage+'.jsonl');assert sha(bank)==read(HERE/'banks.json')['banks'][stage]['sha']
    records=[];folder=HERE/('trips-'+stage)
    for i,line in enumerate(bank.read_bytes().splitlines(),1):
        r=json.loads(line);dest=folder/(r['name']+'.json')
        if not dest.exists():write(dest,rollout(r,modes,weights))
        records.append(read(dest))
        if i%10==0:print(stage,i,flush=True)
    result=summary(records,modes);write(HERE/(stage+'-summary.json'),result)
    print(stage,{k:v['outcomes'].get('SUCCESS',0) for k,v in result['modes'].items()},flush=True)
if __name__=='__main__':main()
