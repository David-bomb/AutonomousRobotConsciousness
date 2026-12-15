"""Physically compare all registered arms with exact prefix sharing and action-by-action checks."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json,os,sys,time
from hard_banks import HERE,RUN,CONTACT,DIP,put,sha,panel
import hard_policy as P
from hard_data import end,step,level,clone,verify,Board,Environment,Status,clear
import numpy as np
import torch
MODES=('uniform','hard-mix','curriculum');SEEDS=(73139,91373)
GRID=json.loads((HERE/'plan.json').read_bytes())['score_grid']
DEST=RUN/'curriculum/hard-terminal'
def nets():
    fr=json.loads((HERE/'fit.json').read_bytes());out={}
    for mode in MODES:
        out[mode]=[]
        for seed in SEEDS:
            e=fr['models'][f'{mode}/{seed}'];p=HERE/e['file'];assert sha(p)==e['sha256']
            out[mode].extend(P.load(p.read_bytes()).models)
    return out
def make_callbacks(model_groups,configs):
    @lru_cache(2048)
    def pred(group,v,h):return P.estimate(model_groups[group],v,h)
    def arm(name,v,h):
        base=P.prior.reference(v,h)
        if name=='W9' or not P.in_scope(v):return int(base.argmax())
        group,gate,individual=configs[name];values,m,proof,q,own=pred(group,v,h)
        values=values if individual is None else values[individual:individual+1]
        return int(P.scores((values,m,proof,q,own),gate).argmax())
    return arm,pred.cache_clear
def drive(row,arms,actor):
    traces={n:(bytearray(),[]) for n in arms};done={};todo=[(Environment(level(row),health_period=2),(None,None),list(arms))]
    b=Board(row)
    while todo:
        e,h,names=todo.pop();seen={}
        while e.status is Status.RUNNING:
            v=e.view;key=(v,h,e.steps%2)
            if key in seen:
                t,ff,rr,prior=seen[key];period=e.steps-t;rep=(e.limit-e.steps-1)//period
                if rep:
                    for n in names:
                        aa,ed=traces[n];seg=bytes(aa[t:]);changes=ed[prior[n]:];aa.extend(seg*rep)
                        for j in range(1,rep+1):ed.extend([[rec[0]+j*period,*rec[1:]] for rec in changes])
                    e.steps+=rep*period;e.refuels+=rep*(e.refuels-ff);e.repairs+=rep*(e.repairs-rr)
            else:seen[key]=(e.steps,e.refuels,e.repairs,{n:len(traces[n][1]) for n in names})
            old=actor('W9',v,h);groups=defaultdict(list)
            for n in names:
                a=old if n=='W9' else actor(n,v,h);aa,ed=traces[n];aa.append(a)
                if a!=old:ed.append([e.steps,old,a,v.fuel,v.health,v.fuel_distance,v.repair_distance])
                groups[a].append(n)
            h=(v.fuel_distance,v.repair_distance);groups=list(groups.items());a,names=groups.pop()
            if groups:seen={}
            for alt,ns in groups:
                other=clone(e);other.step(P.MOVES[alt]);todo.append((other,h,ns))
            e.step(P.MOVES[a])
        final=end(e)
        for n in names:
            aa,ed=traces[n];verify(b,aa,final);done[n]=dict(actions=aa.hex(),terminal=final,changes=ed)
    return done
def register():
    from hard_banks import FRESH
    names=['plan.json','seed-amendment.json','scale-amendment.json','banks.json','hard_data.py','hard_fit.py','hard_banks.py','hard_policy.py','hard_trials.py']
    put(HERE/'selection-lock.json',dict(files={n:sha(HERE/n) for n in names},grid=GRID,modes=MODES,seeds=SEEDS,
        cutoff='Before pick or hold travels. Use two fixed seeds per ensemble; independently choose the gate of each regime, then choose the better of the two H4-heavy regimes on pick. Ranking successes, fewer W9 losses, fewer edits, declaration order.',held=['W9','uniform','hard-mix','curriculum','primary-seed-1','primary-seed-2'],comparators='Per tier, bank and exact paired geometry. Repeat selected primary plus uniform physical ABI on all 200.'))
def register_cohort():
    orig=json.loads((HERE/'selection-lock.json').read_bytes());names=[*orig['files'],'cohort-amendment-20261128T104608Z.json','hard_budget.py']
    assert not list((HERE/'branches').glob('extension-*.json'))
    locks=dict(orig);locks['original_lock']=sha(HERE/'selection-lock.json');locks['files']={n:sha(HERE/n) for n in names}
    locks['sole_scientific_change']='Allow every complete consecutive block of four source shards at the same time cutoff. Evaluation grid, seeds and stock protocol unchanged.'
    put(HERE/'selection-lock-v2.json',locks)
def register_worker_stop():
    prior=json.loads((HERE/'selection-lock-v2.json').read_bytes());assert sha(HERE/'hard_data_registered.py')==prior['files']['hard_data.py']
    revised=dict(prior);revised['previous_lock']=sha(HERE/'selection-lock-v2.json')
    revised['files']={n:sha(HERE/n) for n in [*prior['files'],'hard_data_registered.py']}
    revised['computational_stop']='Finish the in-progress extension map at the fixed 11:15 UTC cutoff and stop requesting additional maps. Original labeler archived, action selection and physics on eligible rows unchanged. Explicit retrospective replay uses the fixed recorded source group.'
    put(HERE/'selection-lock-final.json',revised)
def run(s,lane,lanes):
    if s=='pick':
        model=nets();cfg={f'{k}/{g}':(k,v,None) for k in MODES for g,v in GRID.items()}
    else:
        fr=json.loads((HERE/'freeze.json').read_bytes());model={}
        for k in MODES:
            a=fr['arms'][k];p=HERE/a['file'];assert sha(p)==a['sha256'];model[k]=P.load(p.read_bytes()).models
        cfg={k:(k,fr['arms'][k]['gate'],None) for k in MODES}
        for i in (0,1):cfg[f'primary-seed-{i+1}']=(fr['primary'],fr['arms'][fr['primary']]['gate'],i)
    out=HERE/s;out.mkdir(exist_ok=True);started=time.monotonic();rr=panel(s)
    for i in range(lane,100,lanes):
        f=out/f'{i:03}.json'
        if f.exists():continue
        r=rr[i];actor,clean=make_callbacks(model,cfg);ans=drive(r,['W9',*cfg],actor)
        put(f,dict(i=i,geometry=r['geometry'],tier=r['tier'],arms=ans));clean();clear();P.public.cache_clear()
        if i//lanes%12==0:print(s,lane,i,round(time.monotonic()-started,2),flush=True)
def read(s):
    out=[];rows=panel(s)
    for i,r in enumerate(rows):
        a=json.loads((HERE/s/f'{i:03}.json').read_bytes());assert a['i']==i and a['geometry']==r['geometry'] and a['tier']==r['tier'];out.append(a)
    return out
def freeze():
    lock=json.loads((HERE/'selection-lock-final.json').read_bytes());assert all(sha(HERE/k)==v for k,v in lock['files'].items())
    rr=read('pick');table={}
    for n in rr[0]['arms']:
        def success(k,r):return r['arms'][k]['terminal'][0]=='SUCCESS'
        win=sum(success(n,r) for r in rr);loss=sum(success('W9',r) and not success(n,r) for r in rr)
        gain=sum(not success('W9',r) and success(n,r) for r in rr);changes=sum(len(r['arms'][n]['changes']) for r in rr)
        table[n]=dict(successes=win,gain=gain,loss=loss,edits=changes)
    def rank(k):r=table[k];return r['successes'],-r['loss'],-r['edits']
    best={k:max(GRID,key=lambda g:rank(f'{k}/{g}')) for k in MODES}
    primary=max(MODES[1:],key=lambda k:rank(f'{k}/{best[k]}'))
    model=nets();arms={}
    for k in MODES:
        f=HERE/('frozen.pt' if k==primary else k+'.pt')
        if not f.exists():torch.save(dict(width=model[k][0].width,states=[m.state_dict() for m in model[k]],gate=GRID[best[k]]),f)
        c=P.load(f.read_bytes());assert c.gate==GRID[best[k]] and all(torch.equal(v,n.state_dict()[key]) for m,n in zip(c.models,model[k]) for key,v in m.state_dict().items())
        arms[k]=dict(file=f.name,sha256=sha(f),gate=c.gate)
    put(HERE/'freeze.json',dict(primary=primary,arms=arms,gates=best,pick=table,plan=sha(HERE/'selection-lock-final.json'),fit=sha(HERE/'fit.json')))
    prev=json.loads((CONTACT/'seal.json').read_bytes());rel=lambda p:os.path.relpath(p,DEST).replace('\\','/')
    closure={rel((CONTACT/k).resolve()):v for k,v in prev['files'].items()};assert all(sha((CONTACT/k).resolve())==v for k,v in prev['files'].items())
    closure.update({rel(CONTACT/'seal.json'):sha(CONTACT/'seal.json'),'hard_policy.py':sha(HERE/'hard_policy.py')})
    for k in MODES:
        w=arms[k]['file'];z=dict(entry='hard_policy',weights=w,pythonpath=['.'],files=closure|{w:sha(HERE/w)},extra_train={rel((CONTACT/h).resolve()):v for h,v in prev['extra_train'].items()})
        put(HERE/('seal.json' if k==primary else k+'-seal.json'),z)
    print(primary,best,table['W9'],{k:table[f'{k}/{v}'] for k,v in best.items()},sha(HERE/'seal.json'),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);s=sys.argv[1]
    if s=='register':register()
    elif s=='register-cohort':register_cohort()
    elif s=='register-stop':register_worker_stop()
    elif s=='freeze':freeze()
    else:run(s,*map(int,sys.argv[2:]))
