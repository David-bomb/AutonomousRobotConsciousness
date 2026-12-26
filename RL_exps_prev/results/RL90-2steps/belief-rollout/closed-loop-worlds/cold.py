"""Prospective ordinary full starts, activated only by the causal rules registered before evaluation."""
import argparse,hashlib,json,time
from collections import Counter,defaultdict
from copy import copy
from core import HERE,MOVES,Status,decide,make_environment,save
from ordinary import action
from check_actual import replay
import analysis as A
def freeze():
    a=A.read('causal-assessment.json');d=A.read('terminal-assessment.json') if (HERE/'terminal-assessment.json').exists() else None
    rules={'wave9':None}
    if a['held']['prospective']:
        for r in A.read('rule.json')['rules']:
            if r['h'] in (1,24):rules['H'+str(r['h'])]=dict(horizon=r['h'],threshold=r['threshold'])
    if d is not None and d['held']['prospective']:
        for h,r in zip((1,'terminal'),A.read('terminal-rule.json')['rules']):rules['terminal-H1' if h==1 else 'terminal']=dict(horizon=h,threshold=r['threshold'])
    assert len(rules)>1
    deps={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ('ordinary.py','core.py','native/world_draw.dll','native/paths.bin','rule.json','protocol.json','terminal-plan.json','cold-registration.json')}
    frozen=dict(arms=rules,sha256=deps,domain='Every current observation meeting the original public candidate condition, including repeated proposals. A new pair is initialized at each independent normal A start.')
    if (HERE/'prospective-freeze.json').exists():assert frozen==A.read('prospective-freeze.json')
    else:save(HERE/'prospective-freeze.json',frozen)
def ride(r,rules):
    start=time.perf_counter();done={};todo=[(make_environment(r),(None,None),dict.fromkeys(rules,b''),{n:[] for n in rules})]
    while todo:
        e,pair,paths,edits=todo.pop();seen={}
        while e.status==Status.RUNNING:
            v=e.view;key=(v,pair,e.steps%2);t=e.steps
            if key in seen:
                t0,refuels,repairs,ned=seen[key];period=t-t0;times=(e.limit-t-1)//period
                if times:
                    for name in paths:
                        paths[name]+=paths[name][t0:]*times
                        original=edits[name][ned[name]:]
                        for j in range(1,times+1):edits[name].extend([[z[0]+j*period,*z[1:]] for z in original])
                    e.steps+=times*period;e.refuels+=times*(e.refuels-refuels);e.repairs+=times*(e.repairs-repairs)
            else:seen[key]=(t,e.refuels,e.repairs,{n:len(edits[n]) for n in paths})
            own=decide(v,pair);by=defaultdict(list)
            for n in paths:
                conf=rules[n];a=own if conf is None else action(v,pair,conf['horizon'],conf['threshold'])
                paths[n]+=bytes([a]);by[a].append(n)
                if a!=own:edits[n].append([e.steps,own,a])
            pair=(v.fuel_distance,v.repair_distance)
            groups=list(by.items());a,names=groups.pop()
            for alt,children in groups:
                c=copy(e);c._memory=copy(e._memory);c.step(MOVES[alt]);todo.append((c,pair,{n:paths[n] for n in children},{n:edits[n] for n in children}))
            paths={n:paths[n] for n in names};edits={n:edits[n] for n in names}
            if groups:seen={}
            e.step(MOVES[a])
        for n,aa in paths.items():
            assert len(aa)==e.steps and replay(r,aa)==e.status.name
            done[n]=dict(status=e.status.name,steps=e.steps,actions=aa.hex(),edits=edits[n])
    return dict(geometry=r['geometry'],arms=done,seconds=time.perf_counter()-start)
def run(bank,offset,stride):
    if bank=='first' and offset==0 and (HERE/'.pick-equal-helper').exists():
        # A physical ablation was started on a freed lane while the last pick routes finished.
        while len(list((HERE/'equal-pick').glob('*.json')))<50 and (HERE/'.pick-equal-helper').exists():time.sleep(3)
    if bank=='pick' and offset==1 and not (HERE/'release-parity.json').exists():
        from check_release import check
        check()
    plan=A.read('prospective-freeze.json');rules=plan['arms'];maps=[json.loads(x) for x in (HERE/(bank+'-maps.jsonl')).read_bytes().splitlines()]
    root=HERE/('cold-'+bank);root.mkdir(exist_ok=True)
    equal=HERE/('equal-'+bank);equal.mkdir(exist_ok=True)
    extra='immediate-same-threshold';eq=A.read('equal-threshold-freeze.json')
    extra_rules={extra:dict(horizon=eq['horizon'],threshold=eq['threshold'])}
    order=[j+25*t for j in range(25) for t in (range(4) if j%2==0 else reversed(range(4)))]
    for i in order[offset::stride]:
        p=root/f'{i:03}.json'
        q=equal/f'{i:03}.json'
        if not p.exists():
            z=ride(maps[i],{**rules,**extra_rules});aa=z['arms'].pop(extra)
            save(q,dict(geometry=z['geometry'],arms={extra:aa},shared_seconds=z['seconds']))
            save(p,z)
        elif not q.exists():save(q,ride(maps[i],extra_rules))
        if not i%10:print(bank,i,flush=True)
def summarize(bank):
    rr=[A.read(f'cold-{bank}/{i:03}.json') for i in range(100)];arms={}
    for name in rr[0]['arms']:
        gains=[];losses=[];success=edits=0
        for i,r in enumerate(rr):
            base=r['arms']['wave9']['status']=='SUCCESS';arm=r['arms'][name];win=arm['status']=='SUCCESS';success+=win;edits+=len(arm['edits'])
            if base!=win:(gains if win else losses).append([i,r['geometry']])
        arms[name]=dict(success=success,gains=gains,losses=losses,net=len(gains)-len(losses),edits=edits)
    save(HERE/f'cold-{bank}-results.json',arms);print(bank,arms)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('freeze','run','summarize'));p.add_argument('bank',nargs='?',choices=('pick','first','second'));p.add_argument('--offset',type=int,default=0);p.add_argument('--stride',type=int,default=1);a=p.parse_args()
    if a.mode=='freeze':freeze()
    elif a.mode=='run':run(a.bank,a.offset,a.stride)
    else:summarize(a.bank)
