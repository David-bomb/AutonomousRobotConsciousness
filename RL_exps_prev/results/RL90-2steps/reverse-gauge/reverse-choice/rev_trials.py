"""Full autonomous trips; repeated reversals have the same physical cost as every other move."""
from collections import Counter,defaultdict
from pathlib import Path
import json,os,sys,time
from rev_banks import HERE,RUN,DEST,panel,put,sha
from rev_data import Board,Environment,Status,clone,level,end,verify,clear
import rev_policy as P
from rev_fit import GRID
import torch
FIXED=('W9','joint','fuel-only','any-F','low-stock')
def lock():
    names=['registration.json','bank-registration.json','rev_banks.py','rev_policy.py','rev_data.py','rev_fit.py','rev_trials.py']
    put(HERE/'selection-lock.json',dict(files={n:sha(HERE/n) for n in names},fixed=FIXED,grid=GRID,rule='Registered rescue threshold on distinct training geometry, then complete pick B, fewer W9 losses, fewer changes and declared grid order. If threshold fails, fixed low-stock primary even if pick is negative. Freeze before held.'))
def drive(row,configs):
    arms=list(configs);traces={n:(bytearray(),[],Counter()) for n in arms};todo=[(Environment(level(row),health_period=2),(None,None),arms)];done={};b=Board(row)
    while todo:
        e,h,ns=todo.pop();seen={}
        while e.status is Status.RUNNING:
            v=e.view;k=(v,h,e.steps%2)
            if k in seen:
                t,ff,rr,snap=seen[k];period=e.steps-t;reps=(e.limit-e.steps-1)//period
                if reps:
                    for n in ns:
                        aa,ed,c=traces[n];aa.extend(bytes(aa[t:])*reps);ne,old=snap[n];changes=ed[ne:]
                        for j in range(1,reps+1):ed.extend([[a[0]+j*period,*a[1:]] for a in changes])
                        for stat,now in list(c.items()):c[stat]+=reps*(now-old.get(stat,0))
                    e.refuels+=reps*(e.refuels-ff);e.repairs+=reps*(e.repairs-rr);e.steps+=reps*period
            else:seen[k]=(e.steps,e.refuels,e.repairs,{n:(len(traces[n][1]),dict(traces[n][2])) for n in ns})
            q=P.baseline(v,h);old=int(q.argmax());item=P.event(v,h);groups=defaultdict(list)
            for name in ns:
                cfg=configs[name];a=P.act(v,h,q,cfg['method'],cfg);aa,ed,c=traces[name];aa.append(a)
                if item:
                    kind,back=item;c[kind+'_all']+=1;c[kind+('_already_back' if back==old else '_disagree')]+=1
                if a!=old:
                    assert item is not None and a==item[1] and v.moved
                    ed.append([e.steps,*v.position,old,a,P.MOVES.index(v.last_move),v.fuel,v.health,v.fuel_distance,v.repair_distance,*h,item[0]])
                groups[a].append(name)
            newh=(v.fuel_distance,v.repair_distance);branches=list(groups.items());a,ns=branches.pop()
            if branches:seen={}
            def apply(env,m):
                env.step(P.MOVES[m])
                if m!=old:
                    dx,dy=P.MOVES[m].value
                    assert env.moved and env.position==(v.position[0]+dx,v.position[1]+dy) and (env.view.fuel_distance,env.view.repair_distance)==h
            for extra,other in branches:
                copy=clone(e);apply(copy,extra);todo.append((copy,newh,other))
            apply(e,a);h=newh
        term=end(e)
        for name in ns:
            aa,ed,c=traces[name];verify(b,aa,term);done[name]=dict(actions=aa.hex(),terminal=term,reversals=ed,opportunities=c)
    return done
def configs(split):
    if split!='pick':
        f=json.loads((HERE/'freeze.json').read_bytes());out={n:{'method':n} for n in FIXED};cfg=json.loads((HERE/'weights.json').read_bytes())
        assert sha(HERE/'weights.json')==f['weight_sha256'];out['primary']=cfg;return out
    model=json.loads((HERE/'terminal-model.json').read_bytes());out={n:{'method':n} for n in FIXED}
    if model['method']=='learned':out.update({g:model|{'gate':grid} for g,grid in GRID.items()})
    return out
def run(split,lane,lanes):
    start=time.monotonic();cs=configs(split);out=HERE/split;out.mkdir(exist_ok=True)
    for i,r in enumerate(panel(split)):
        if i%lanes!=lane:continue
        p=out/f'{i:03}.json'
        if p.exists():continue
        result=drive(r,cs);put(p,dict(index=i,geometry=r['geometry'],tier=r['tier'],arms=result));clear();P.baseline.cache_clear();P.known_goals.cache_clear()
        if i//lanes%12==0:print(split,lane,i,round(time.monotonic()-start,1),flush=True)
def freeze():
    lockfile=json.loads((HERE/'selection-lock.json').read_bytes());assert all(sha(HERE/k)==v for k,v in lockfile['files'].items())
    model=json.loads((HERE/'terminal-model.json').read_bytes());fit=json.loads((HERE/'fit.json').read_bytes());assert sha(HERE/'terminal-model.json')==fit['model']
    cases=[]
    for i,row in enumerate(panel('pick')):
        d=json.loads((HERE/'pick'/f'{i:03}.json').read_bytes());assert d['geometry']==row['geometry'];cases.append(d['arms'])
    table={}
    for arm in configs('pick'):
        pairs=[(s['W9']['terminal'][0]=='SUCCESS',s[arm]['terminal'][0]=='SUCCESS') for s in cases]
        table[arm]=dict(success=sum(b for a,b in pairs),gain=sum(b and not a for a,b in pairs),loss=sum(a and not b for a,b in pairs),edits=sum(len(s[arm]['reversals']) for s in cases))
    if fit['qualified']:
        selected=max(GRID,key=lambda n:(table[n]['success'],-table[n]['loss'],-table[n]['edits']));config=model|{'gate':GRID[selected]}
    else:selected='low-stock';config=model
    put(HERE/'weights.json',config);put(HERE/'freeze.json',dict(primary=selected,qualified=fit['qualified'],registration=sha(HERE/'selection-lock.json'),fit=sha(HERE/'fit.json'),table=table,weight_sha256=sha(HERE/'weights.json')))
    previous=json.loads((P.BASE/'seal.json').read_bytes());rel=lambda p:os.path.relpath(p,DEST).replace('\\','/')
    files={rel((P.BASE/k).resolve()):v for k,v in previous['files'].items()};assert all(sha((P.BASE/k).resolve())==v for k,v in previous['files'].items())
    files.update({rel(P.BASE/'seal.json'):sha(P.BASE/'seal.json'),'rev_policy.py':sha(HERE/'rev_policy.py'),'weights.json':sha(HERE/'weights.json')})
    put(HERE/'seal.json',dict(entry='rev_policy',weights='weights.json',pythonpath=['.'],files=files,extra_train={rel((P.BASE/k).resolve()):v for k,v in previous['extra_train'].items()}))
    print(selected,table,sha(HERE/'seal.json'),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);name=sys.argv[1]
    if name=='lock':lock()
    elif name=='freeze':freeze()
    else:run(name,*map(int,sys.argv[2:]))
