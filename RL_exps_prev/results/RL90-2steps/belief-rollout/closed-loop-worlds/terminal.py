"""Drive actual W9 until an observed hypothetical success/failure or a proved deterministic cycle."""
import argparse,hashlib,json,time
from copy import copy
import numpy as np
from core import HERE,MOVES,Status,decide,save,simulated,unpack
import analysis as A
def trace(e0,v,pair,phase,first):
    e=copy(e0);e._memory=copy(e0._memory);e.steps=phase;e.limit=phase+8*len(e.level.grid)*len(e.level.grid[0])
    prior=pair;seen={};aa=bytearray();cycle=None
    while e.status==Status.RUNNING:
        o=e.view
        if aa:
            key=(o,prior,e.steps%2)
            if key in seen:cycle=seen[key];break
            seen[key]=len(aa);a=decide(o,prior)
        else:a=first
        prior=(o.fuel_distance,o.repair_distance);e.step(MOVES[a]);aa.append(a)
    return dict(first=first,phase=phase,actions=aa.hex(),cycle_start=cycle,
        status='CYCLE' if cycle is not None else e.status.name,success=int(e.status==Status.SUCCESS),
        final_f=e.fuel,final_hp=e.health,final_position=list(e.position))
def extended(t,n):
    aa=bytes.fromhex(t['actions'])
    if t['cycle_start'] is None:return aa[:n]
    loop=aa[t['cycle_start']:]
    return (aa+loop*((n+len(loop)-1)//len(loop)))[:n]
def run(mode,offset,stride):
    pilot=mode=='pilot';original='pilot' if pilot else 'predictions';folder=HERE/('terminal-'+('pilot' if pilot else 'full'));folder.mkdir(exist_ok=True)
    cases={c['id']:c for c in A.read('public.json')}
    ids=A.read('pilot-ids.json') if pilot else A.read('terminal-scale.json')['ids']
    for j,key in enumerate(ids[offset::stride]):
        dest=folder/(key+'.json')
        if dest.exists():continue
        start=time.perf_counter();c=cases[key];v,pair=unpack(c['obs']);source=A.read(original+'/'+key+'.json')
        worlds=[]
        for world in source['worlds'][:2]:
            e0=simulated(world['flat'].encode(),v,pair);traces=[]
            for t0 in world['traces']:
                t=trace(e0,v,pair,t0['phase'],t0['first'])
                assert extended(t,24)==bytes.fromhex(t0['actions'])
                assert t['success']<=t0['tail'][3]
                traces.append(t)
            worlds.append(dict(geometry=world['geometry'],traces=traces))
        save(dest,dict(id=key,seconds=time.perf_counter()-start,worlds=worlds))
        if not j%16:print(key,j,flush=True)
def scale():
    rows=[json.loads(p.read_bytes()) for p in (HERE/'terminal-pilot').glob('*.json')];assert len(rows)==32
    seconds=np.array([r['seconds'] for r in rows]);cases=A.read('public.json');pilot=seconds.mean()
    held=[c['id'] for c in cases if c['split']=='held'];train=sorted((c for c in cases if c['split']=='train'),key=lambda c:hashlib.sha256(f'terminal{c["geometry"]}:{c["branch"]}'.encode()).hexdigest())
    n=len(train) if pilot*len(cases)<=75*60 else 300 if pilot*(300+len(held))<=75*60 else 120
    selected=[c['id'] for c in train[:n]]+held
    out=dict(ids=selected,train=min(n,len(train)),held=len(held),seconds=seconds.sum(),median=np.median(seconds),estimate_minutes_full=pilot*len(cases)/60,estimate_minutes_selected=pilot*len(selected)/60,
             ticks=sum(len(bytes.fromhex(t['actions'])) for r in rows for w in r['worlds'] for t in w['traces']))
    save(HERE/'terminal-scale.json',out);print({k:v for k,v in out.items() if k!='ids'})
def scores(split):
    ids=set(A.read('terminal-scale.json')['ids']);base=[r for r in A.load(split) if r['id'] in ids]
    for r in base:
        z=A.read('terminal-full/'+r['id']+'.json');seq=[w['traces'] for w in z['worlds']]
        delta=np.mean([traces[i+1]['success']-traces[i]['success'] for traces in seq for i in (0,2)]) if seq else 0.
        r['signed']=[r['signed'][0],float(delta)]
    return base
def fit():
    rows=scores('train');rules=[]
    for k in (0,1):
        stats=[(t,A.metric(A.chosen(rows,k,t))) for t in A.THRESHOLDS]
        t,ms=max(stats,key=lambda z:(z[1]['net'],-z[1]['interventions'],z[0]))
        rules.append(dict(threshold=t,training=ms))
    frozen=dict(rules=rules,train=len(rows),plan=hashlib.sha256((HERE/'terminal-plan.json').read_bytes()).hexdigest())
    if (HERE/'terminal-rule.json').exists():assert A.read('terminal-rule.json')==frozen
    else:A.write('terminal-rule.json',frozen)
    print([(r['threshold'],r['training']['net']) for r in rules])
def assess():
    rows=scores('held');rules=A.read('terminal-rule.json')['rules'];results=[]
    for source in (rows,[r for r in rows if r['index']!=0]):
        output=[]
        for k,rule in enumerate(rules):
            groups=[[r['signed'][k] for r in source if r['actual']==e] for e in (1,0,-1)]
            ms=A.metric(A.chosen(source,k,rule['threshold']));output.append(dict(map_paired=ms,gain_vs_loss_auc=A.auc(groups[0],groups[2]),gain_vs_rest_auc=A.auc(groups[0],groups[1]+groups[2]),common_thresholds={str(t):A.metric(A.chosen(source,k,t)) for t in A.THRESHOLDS}))
        diff=output[1]['map_paired']['net']-output[0]['map_paired']['net']
        results.append(dict(rows=len(source),arms=output,net_difference=diff,prospective=(diff>=2 and output[1]['map_paired']['net']>=2 and output[1]['map_paired']['gains']>=2)))
    A.write('terminal-assessment.json',dict(held=results[0],sensitivity_without_0=results[1],rules_sha256=hashlib.sha256((HERE/'terminal-rule.json').read_bytes()).hexdigest()));A.write('terminal-held-paired.json',rows);print(results[0])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['pilot','scale','full','fit','assess']);p.add_argument('--offset',type=int,default=0);p.add_argument('--stride',type=int,default=1);a=p.parse_args()
    if a.mode in ('pilot','full'):
        while a.mode=='full' and (HERE/'.priority-cold').exists():time.sleep(8)
        run(a.mode,a.offset,a.stride)
    else:globals()[a.mode]()
