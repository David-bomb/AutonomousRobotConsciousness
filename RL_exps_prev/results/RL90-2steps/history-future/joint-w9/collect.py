"""Historical fixed proposals and new paired interventions on whole, separately registered geometries."""
import argparse,hashlib,json,time
from collections import Counter
from pathlib import Path
from banks import LAB,P,sha,write
from joint_model import MOVES,Status,clone,core,evaluate,evidence,paired,pc,w9
OLD=LAB/'projects/diplom-rl90-capacity-filter/paired-history'
HIST=LAB/'projects/diplom-rl90-policy-history/replay-origins'
BEL=LAB/'projects/diplom-rl90-belief-rollout/closed-loop-worlds'
def read(p):return json.loads(p.read_bytes())
def physical_step(e,a):
    v=e.view;e.step(MOVES[a]);return (v.fuel_distance,v.repair_distance)
def drive(e,old,aa):
    aa=bytearray(aa);seen={}
    while e.status is Status.RUNNING:
        v=e.view;k=(v,old,e.steps%2);prior=seen.get(k)
        if prior is None:seen[k]=(e.steps,e.refuels,e.repairs)
        else:
            step,fs,rs=prior;period=e.steps-step;copies=(e.limit-e.steps-1)//period
            if copies:
                aa.extend(bytes(aa[step:])*copies);e.steps+=copies*period
                e.refuels+=copies*(e.refuels-fs);e.repairs+=copies*(e.repairs-rs)
        a=w9(v,old);old=physical_step(e,a);aa.append(a)
    assert len(aa)==e.steps
    return dict(status=e.status.name,actions=aa.hex(),steps=e.steps,fuel=e.fuel,hp=e.health,refuels=e.refuels,repairs=e.repairs)
def collect(row):
    e=pc.env(row);old=(None,None);prefix=bytearray();events=[];positions=set();seen=set();reason='terminal'
    while e.status is Status.RUNNING:
        v=e.view;known=sum(sum(c not in '?FR' for c in s) for s in v.memory)
        if known>39:reason='irreversible-footprint-bound';break
        k=(v,old,e.steps%2)
        if k in seen:reason='exact-cycle';break
        seen.add(k);own=w9(v,old)
        if v.position not in positions and paired.applicable(v,old):
            offer=paired.original(v,old,own)
            if offer is not None:
                alt,margin,_=offer;alt=int(alt);assert alt!=own
                events.append((clone(e),old,bytes(prefix),own,alt,float(margin)));positions.add(v.position)
                if len(events)==2:reason='two-positions';break
        old=physical_step(e,own);prefix.append(own)
    output=dict(geometry=row['geometry'],scan_end=reason,scanned=e.steps,scan_actions=prefix.hex(),baseline=None,branches=[])
    if events:
        output['baseline']=drive(e,old,prefix)
        for child,h,pre,own,alt,margin in events:
            v=child.view;snapshot=core.pack(v,h);prior=physical_step(child,alt)
            trip=drive(child,prior,pre+bytes([alt]))
            output['branches'].append(dict(step=len(pre),obs=snapshot,own=own,alternative=alt,margin=margin,trip=trip))
    return output
def historical():
    dest=P/'historical';dest.mkdir(exist_ok=True);source=BEL/'ordinary-labelled-train.json';assert sha(source)=='261aca6f1025d01d9e295870e1cc1cbc72df8ed5efe40473a3ab74a6184569df'
    cases=read(source);stats=Counter()
    for c in cases:
        rec=read(OLD/'proposal-records'/(c['id']+'.json'))
        if rec['fields'] is None:continue
        path=dest/(c['id']+'.json')
        if not path.exists():
            v,h=core.unpack(c['obs']);own=w9(v,h);offer=paired.original(v,h,own)
            assert paired.applicable(v,h) and (own,int(offer[0]))==(c['own'],c['alternative'])
            ev=read(HIST/'external'/(c['id']+'.json'))['evidence'];r=evaluate(v,h,own,c['alternative'],ev)
            for name in ('raw','policy'):
                assert r['prior'][name]['action']==rec['fields'][name]['selected'] and abs(r['prior'][name]['delta']-rec['fields'][name]['delta'])<1e-10
            write(path,dict(id=c['id'],geometry=c['geometry'],step=c['step'],obs=c['obs'],parent=c['actual_parent'],changed=c['actual_alternative'],prediction=r))
        stats['branches']+=1
        if stats['branches']%12==0:print('historical',stats['branches'],flush=True)
    assert stats['branches']==129
    dest=P/'supplement';dest.mkdir(exist_ok=True);count=0
    for f in sorted((OLD/'causal-trips').glob('*.json')):
        source=read(f)
        for j,b in enumerate(source['branches']):
            e=b['event']
            if not e['applicable']:continue
            count+=1;path=dest/(f.stem+f'-{j}.json')
            if path.exists():continue
            saved=read(OLD/'observations-causal'/(e['key']+'.json'));v=pc.restore(e['view']);h=tuple(e['previous']);own=w9(v,h)
            assert saved['view']==e['view'] and tuple(saved['previous'])==h and own==e['own'] and int(paired.original(v,h,own)[0])==e['alternative']
            r=evaluate(v,h,own,e['alternative'],saved['evidence'])
            assert r['prior']['policy']['action']==e['policy_actions']['policy']
            write(path,dict(id=path.stem,geometry=source['geometry'],step=e['step'],obs=core.pack(v,h),parent=source['baseline']['outcome'],changed=b['trip']['outcome'],prediction=r))
    assert count==6;print('historical and supplement complete',stats,count,flush=True)
def fresh(offset,stride):
    dst=P/'new-trips';dst.mkdir(exist_ok=True);sc=P/'new-scores';sc.mkdir(exist_ok=True);summary=Counter()
    # Rotate among all four tiers so that each process gets a mix of cheap and expensive levels.
    order=[100*b+j+25*t for j in range(25) for b in range(20) for t in (range(4) if (j+b)%2==0 else reversed(range(4)))]
    maps=[json.loads(x) for b in range(20) for x in (P/'banks'/f'train-{b:02}.jsonl').read_bytes().splitlines()]
    for i in order[offset::stride]:
        path=dst/f'{i:04}.json';row=maps[i]
        if not path.exists():write(path,collect(row))
        rec=read(path);assert rec['geometry']==row['geometry']
        for j,b in enumerate(rec['branches']):
            key=f'{i:04}-{j}';f=sc/(key+'.json')
            if not f.exists():
                v,h=core.unpack(b['obs']);r=paired.assess(v,h,b['own']);assert r is not None and r['alternative']==b['alternative']
                z=evaluate(v,h,b['own'],b['alternative'],r['evidence'])
                assert z['prior']['policy']['action']==r['fields']['policy']['selected']
                write(f,dict(id=key,geometry=row['geometry'],batch=i//100,step=b['step'],obs=b['obs'],parent=rec['baseline']['status'],changed=b['trip']['status'],prediction=z))
        summary.update(maps=1,branches=len(rec['branches']))
        if summary['maps']%40==0:print('fresh',offset,dict(summary),flush=True)
    print('done',offset,dict(summary),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('historical','fresh','historical-then-fresh'));p.add_argument('--offset',type=int,default=0);p.add_argument('--stride',type=int,default=1);a=p.parse_args()
    if a.mode!='fresh':historical()
    if a.mode!='historical':fresh(a.offset,a.stride)
