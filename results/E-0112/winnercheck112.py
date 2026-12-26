"""H-03/H-13/H-19. Independent reduction of all original and supplementary contestants.
The two arms are read independently. No calls to selection or training implementations.
"""
from scope112 import *
import collections as co,zlib
HERE=Path(__file__)
OUT=X/'checks/native-choice'/digest(HERE)[:10]
CUT=X/'native-cut'; EXTRA=X/'extra-coverage'; FULL=X/'experience'
PPO={'grpo-g32-ppo-s95002','llds-g32-ppo-s95002'}
OBS='grpo-g16-grpo-s95002-obstacle-bridge'
def evidence(root):
    d=read(root/'verified.json')
    require(d['registration']==digest(root/'registration.json'),name(root))
    return d
def open_tape(folder,identity):
    dirs=list(folder.glob('gen-*'));require(len(dirs)==1,'ambiguous generation')
    p=dirs[0]
    require(digest(p/'receipt.json')==(p/'COMMIT').read_text('ascii').strip(),'commit')
    r=read(p/'receipt.json')
    require(r['semantic']==identity and r['tape']==digest(p/'tape.bin'),'tape')
    rows=zlib.decompress((p/'tape.bin').read_bytes()).splitlines()
    require(len(rows)==r['end']['groups'],'groups')
    return rows
def examine(arm):
    cfg=read(CUT/'registration.json')['spec']
    stats=evidence(CUT)['detail'];info=evidence(FULL)['detail']
    b=FULL/arm/'selected.z'
    require(digest(b)==info['data'],'result bytes')
    actual=json.loads(zlib.decompress(b.read_bytes()))
    train=F/'family-frontier/train.json'
    ids={t['task_id']:t['name'] for t in read(train)['native']}
    require(len(ids)==960,'native universe')
    candidates=co.defaultdict(list);counts=co.Counter();visits=co.Counter();all_attempts=0
    witnesses={};preserve=None
    def add(a,i,t,g):
        nonlocal all_attempts
        for j,r in enumerate(g['rides']):
            require(r['name']==ids[t] and r['success']==(r['status']=='SUCCESS'),'task')
            all_attempts+=1
            if r['success']:
                require(0<r['actual_return']<=1 and len(r['commands'])==r['steps']>0,'reward and length')
                candidates[t].append(dict(source_branch=a,source_group=i,source_ride=j,**r))
    def rank(r):return r['steps'],r['commands']
    def selection(omit=frozenset()):
        return {t:min(v,key=rank)for t,cs in candidates.items() if (v:=[r for r in cs if r['source_branch'] not in omit])}
    extra=cfg['protocol']['goals']['source']
    for a,n in cfg['protocol']['order']:
        c=cfg['conditions'][a];folder=[p for p in (X/'head',X/'first')if(p/arm/c['stage']).is_dir()]
        require(len(folder)==1 and c['stage']==a+'-'+str(n),'order')
        require(c==evidence(folder[0])['outputs'][a][-1],'registered endpoint')
        rows=open_tape(folder[0]/arm/c['stage'],c['key'])
        require(len(rows)==c['groups'] and json.loads(rows[-1])['commands']==c['commands']>=n and
            (len(rows)==1 or json.loads(rows[-2])['commands']<n),'cut')
        if a==extra:preserve=rows
        seen=set();won=set()
        for i,line in enumerate(rows,1):
            g=json.loads(line);require(g['group']==i,'position')
            t=g['task']
            if t not in ids:continue
            visits[t]+=1;seen.add(t)
            add(a,i,t,g)
            if any(r['success']for r in g['rides']):won.add(t)
        expected=stats['by_source'][a]
        require((len(seen),len(won))==(expected['seen'],expected['wins']),'per-source')
        witnesses[a]=dict(id=c['key'],seen=len(seen),won=len(won))
    require(len(witnesses)==84 and PPO|{OBS}<=witnesses.keys(),'sources')
    nominal=selection()
    missing=set(ids)-set(visits)
    require(missing==set(stats['missing']) and len(nominal)==stats['successes'] and sum(visits.values())==stats['groups'],'coverage')
    require(all(actual['native'].get(t)==v for t,v in nominal.items()),'original decisions changed')
    before=all_attempts
    newrows=open_tape(EXTRA/arm/'last-missing',evidence(EXTRA)['detail']['proof']['key'])
    require(newrows[:len(preserve)]==preserve,'R2 prefix')
    enrolled={}
    for i,line in enumerate(newrows[len(preserve):],len(preserve)+1):
        g=json.loads(line);t=g['task']
        if t in missing and t not in enrolled:
            require(i==g['group'] and len(g['rides'])==4 and actual['supplement']['selected'][t]['group']==i,'first quartet')
            enrolled[t]=i
            add(extra,i,t,g)
    require(set(enrolled)==missing and all_attempts-before==4*len(missing),'material')
    best=selection()
    require(best==actual['native'] and len(best)==info['native']['tasks'] and
            dict(co.Counter(v['source_branch']for v in best.values()))==actual['branches'],'full selection')
    for t,cs in candidates.items():
        counts['multi']+=len(cs)>1
        counts['winners']+=len(cs)
        counts['same_length']+=sum(r['steps']==best[t]['steps']for r in cs)>1
        counts['same_path']+=sum(r['commands']==best[t]['commands']for r in cs)>1
        counts['cross_tie']+=len({r['source_branch'] for r in cs if rank(r)==rank(best[t])})>1
    out={}
    for k,omit in [('PPO',PPO),*((s,{s})for s in sorted(PPO|{OBS}))]:
        alt=selection(omit)
        taken={t:r for t,r in best.items()if r['source_branch']in omit}
        require(all(alt[t]==v for t,v in best.items()if t not in taken),'other change')
        out[k]=dict(chosen=len(taken),absent=len(set(best)-set(alt)),
            other_commands=sum(alt[t]['commands']!=r['commands']for t,r in taken.items()if t in alt),
            equal_commands=sum(alt[t]['commands']==r['commands']for t,r in taken.items()if t in alt),
            groups=sorted(set(r['source_group']for r in taken.values())),remaining=len(alt))
    return dict(train=digest(train),nominal=sha(pack(nominal)),final=sha(pack(best)),totals=counts,omissions=out,
        original_attempts=before,extra_attempts=all_attempts-before,first_quartets=enrolled,sources=witnesses)
if __name__=='__main__':
    a,b=map(examine,'AB');require(a==b,'A B')
    save(OUT/'verified.json',dict(roots={name(p):digest(p/'verified.json')for p in (CUT,EXTRA,FULL)},evidence=a,
      script=digest(HERE),limit='offline selection only, no parameter effects claimed'))
    print(name(OUT),a['totals'],a['omissions'])
