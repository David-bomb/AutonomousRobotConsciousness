"""M-33. Isolate direct membership, then reapply the original coverage rule. No training or dev."""
from scope112 import *
import cutlist112
import winnercheck112 as base
import collections,zlib
HERE=Path(__file__);ROOT=X/'checks/llds-ppo-use'/digest(HERE)[:10]
ARCH=X/'checks/llds-ppo-source/7a97a88451'
ALTERNATE=X/'checks/llds-ppo-policy/aa0f0cd391'
ORIGINAL=X/'first'
K='llds-g32-ppo-s95002';T=K+'-262144'
def steps(arm,source):
    if source==ALTERNATE:
        p=read(source/'matched.json')
        require(p['steps']==digest(source/arm/'proof.json') and p['source']==digest(source/'verified.json'),'match')
    c=base.evidence(source)['outputs'][K][-1]
    require(c['stage']==T,'endpoint')
    rows=base.open_tape(source/arm/T,c['key']);groups=list(map(json.loads,rows))
    require(groups[-2]['commands']<262144<=c['commands']==groups[-1]['commands']and c['updates']==groups[-1]['updates']==sum(x['applied']for x in groups),'budget')
    require(all(g['group']==i and len(g['rides'])==len(g['adv'])==32 and g['applied']==len(g['norms']) and not g['pending']
                for i,g in enumerate(groups,1)),'LLDS batches')
    if source==ALTERNATE:
        log=read(source/arm/'proof.json')
        for g,v in zip(groups,log,strict=True):
            require(g['group']==v['group'] and g['norms'][0]==v['first'][2] and v['updates']==g['applied'] and v['adv']==sha(pack(g['adv'])) and
                    v['aligned']['zero']==v['aligned']['n'] and (any(g['adv'])or not g['norms'][0]),'pre-update')
    z=[r for r in groups if not any(r['adv'])]
    return groups,dict(**c,zero=len(z),nonzero_first=sum(r['norms'][0]>0 for r in z),wins=sum(r['wins']for r in groups),rides=len(groups)*32)
def rank(r):return r['steps'],r['commands']
def build(arm,alternative):
    cfg=read(base.CUT/'registration.json')['spec'];source=cfg['protocol']['goals']['source']
    native=read(F/'family-frontier/train.json')['native'];ids={r['task_id']:r['name'] for r in native}
    old=base.FULL/arm/'selected.z'
    require(digest(old)==base.evidence(base.FULL)['detail']['data'],'bank')
    actual=json.loads(zlib.decompress(old.read_bytes()))
    challenge=read(ARCH/'manifest.json')['experiments']['consumed']['W1']['task']
    require(actual['native'][challenge]['source_branch']==K and len(ids)==960,'selected route')
    left,right={},{}
    seen=set();common=set();swap=set()
    def merge(bank,k,g):
        t=g['task']
        require(t in ids,'native')
        for j,r in enumerate(g['rides']):
            require(r['name']==ids[t] and r['success']==(r['status']=='SUCCESS'),'task')
            if r['success'] and (t not in bank or rank(r)<rank(bank[t])):
                bank[t]=dict(source_branch=k,source_group=g['group'],source_ride=j,**r)
    current,a=steps(arm,ORIGINAL)
    changed,b=steps(arm,ALTERNATE)if alternative else (current,a)
    require(current[0]['rides']==changed[0]['rides'],'initial group')
    visited=[]
    for k,n in cfg['protocol']['order']:
        c=cfg['conditions'][k];folder=next(p for p in (X/'head',ORIGINAL)if (p/arm/c['stage']).is_dir())
        require(c==base.evidence(folder)['outputs'][k][-1] and c['stage']==k+'-'+str(n),'order')
        visited.append(k)
        if k==K:
            for g in current:
                if g['task'] in ids:seen.add(g['task']);merge(left,k,g)
            for g in changed:
                if g['task'] in ids:swap.add(g['task']);merge(right,k,g)
        else:
            for i,line in enumerate(base.open_tape(folder/arm/c['stage'],c['key']),1):
                g=json.loads(line);require(i==g['group'],'order')
                if g['task'] in ids:
                    common.add(g['task']);merge(left,k,g);merge(right,k,g)
    require(len(visited)==len(set(visited))==84 and K in visited,'only one change')
    short=set(ids)-common-seen;other=set(ids)-common-swap
    require(short==set(actual['supplement']['selected'])and len(short)==31,'coverage')
    def describe(old,new):
        route=sorted(t for t in old.keys()&new.keys()if rank(old[t])!=rank(new[t]))
        source_only=sorted(t for t in old.keys()&new.keys()if rank(old[t])==rank(new[t])and old[t]!=new[t])
        return dict(n0=len(old),n1=len(new),gained=sorted(new.keys()-old.keys()),lost=sorted(old.keys()-new.keys()),changed=route,provenance=source_only)
    nominal=describe(left,right);dynamic=dict(right)
    def fill(items,want):
        missing=set(want)
        for group in r2:
            t=group['task']
            if t not in missing:continue
            require(len(group['rides'])==4,'R2 first quartets')
            merge(items,source,group);missing.remove(t)
        require(not missing,'R2 coverage')
    r2=[json.loads(line)for line in base.open_tape(base.EXTRA/arm/'last-missing',base.evidence(base.EXTRA)['detail']['proof']['key'])]
    fill(left,short);fill(right,short);fill(dynamic,other)
    require(left==actual['native'] and len(left)==278,'bank proof')
    for t in short:require(actual['supplement']['selected'][t]['group']==next(r['group']for r in r2 if r['task']==t),'first eligible group')
    first={k:next((u['group'] for u,v in zip(current,changed)if u[k]!=v[k]),None)for k in ('task','rides','adv','norms','mean_loss','commands')}
    delta=describe(left,dynamic)
    detail=set().union(*(set(delta[k])for k in ('gained','lost','changed','provenance')))|{challenge}
    return dict(control=a,treatment=b,old=sha(pack(left)),fixed=sha(pack(right)),dynamic=sha(pack(dynamic)),
          impact={t:[left.get(t),dynamic.get(t)]for t in sorted(detail)},focus=challenge,
          first=first,coverage=dict(base=len(short),new=len(other),recovered=sorted(short-other),missing=sorted(other-short)),
          equal_route=challenge in dynamic and rank(left[challenge])==rank(dynamic[challenge]),
          nominal=nominal,fixed_supplement=describe(left,right),with_coverage=delta)
def run(mode):
    require(mode in ('before','after'),'comparison')
    paths=[HERE,Path(cutlist112.__file__),Path(base.__file__),ARCH/'manifest.json',ALTERNATE/'registration.json',
       F/'family-frontier/train.json',*[r/'verified.json'for r in (base.CUT,base.FULL,base.EXTRA,ORIGINAL,X/'head')]]
    if mode=='after':paths.extend([ALTERNATE/'matched.json',ROOT/'before/verified.json'])
    p=ROOT/mode
    reg=save(p/'registration.json',dict(inputs={name(q):digest(q)for q in paths},
             protocol='one LLDS-PPO producer out of 84, tie (length, commands, order). Score fixed 31 and recompute uncovered ids under R2.'))
    a,b=[build(arm,mode=='after')for arm in 'AB']
    require(a==b,'A/B mismatch')
    if mode=='before':require(a['old']==a['dynamic']==a['fixed'],'control')
    else:require(a['old']==read(ROOT/'before/verified.json')['comparison']['old'],'baseline')
    save(p/'verified.json',dict(registration=reg,comparison=a))
    print(name(p),a['control'],a['treatment'],a['first'],a['coverage'],a['with_coverage'],a['equal_route'])
if __name__=='__main__':run(sys.argv[1])
