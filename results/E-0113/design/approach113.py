"""Separate exercise order from the sampled geometry. No command or path is an input."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import os
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import scope113 as s
import corpus113 as data
import session113 as st

SEED=11310
BOUNDS=((1,3),(4,8),(9,16))
ROOT=s.HERE/'design/i-lessons-01'
FILES=('corpus113','session113','lessons113','design/approach113')


def proposal():
    return dict(seed=SEED,split=st.SPLIT_SHA,inputs=s.BASE_CODE,source=s.TRAIN_SHA,code=s.sources(*FILES),
                ranges=[list(v)for v in BOUNDS],native='exact E-0093 learn x900, same last waves in both arms',
                filter='native mandatory type, same type still mandatory, physically reachable, new start only',
                allocation='all complete triples, one type per map by hash, no retries or quotas',
                order='same parent in every position, permutation of its three approaches only',width=16)


def key(*v):
    return st.key([SEED,*v])


def classify(task,c):
    level=task.level
    return task.direct>(level.fuel if c=='F'else 2*level.health)


def distance(grid,targets):
    from maze.grid import wave
    return {p:d for p,d,_ in wave(grid,targets)}


def sites(m,task,c,drop):
    from route_length import shortest_finish
    from maze.levels import Level
    m0=m.level
    bound=m0.fuel if c=='F'else 2*m0.health
    if not classify(task,c):
        drop[c+'-not-required']+=1
        return None
    s.check(m.posts[c],'impossible original service')
    direct=distance(m0.grid,[m0.goal])
    d=distance(m0.grid,m.posts[c])
    items=[]
    mask=0
    for stage,(lo,hi)in enumerate(BOUNDS):
        pool=[a for a in m.cells if a not in (m0.start,m0.goal) and
              lo<=d.get(a,-1)<=min(bound,hi) and direct.get(a,0)>bound]
        at=None
        for a in sorted(pool,key=lambda pos:key('entry',m.name,c,stage,pos)):
            level=Level(m0.title,m0.grid,a,m0.goal,m0.fuel,m0.health)
            length=shortest_finish(level,8*len(level.grid)*len(level.grid[0]),2)
            if length is None:
                continue
            t=m.altered('approach-'+c,a,level.goal,level.fuel,level.health,direct[a])
            s.check(t.length==length and t.level==level and classify(t,c),'filter mismatch')
            at=dict(stage=stage,type=c,lead=d[a],task=t.record())
            break
        if at is None:
            why='no-pool' if not pool else 'not-feasible'
            drop[f'{c}-{stage}-{why}']+=1
        else:
            mask|=1<<stage
            items.append(at)
    drop[f'{c}-mask-{mask:03b}']+=1
    return items if mask==7 else None


def plan(rows):
    from lessons113 import Map
    packs={};native={};family={};reasons=Counter();eligibility=Counter()
    for row in rows:
        m=Map(row)
        base=m.task()
        f=family[m.name]=m.family
        native[m.name]=base.record()
        required=''.join(c for c in 'FR' if classify(base,c))
        eligibility[required or 'optional']+=1
        pools={c:sites(m,base,c,reasons)for c in 'FR'}
        valid=[c for c,pack in pools.items() if pack is not None]
        if not valid:
            reasons['dropped-incomplete' if required else 'dropped-optional']+=1
            continue
        if len(valid)==2:
            reasons['two-complete-types']+=1
        c=min(valid,key=lambda v:key('type',m.name,v))
        pack=pools[c]
        s.check(len({t['task']['a']for t in pack})==3,'same start')
        packs[m.name]=dict(family=f,type=c,rows=pack)
    return native,family,packs,reasons,eligibility


def native_order(rows):
    # Match H, including the native phase's within-family ordering.
    rng=random.Random(11308)
    keys=sorted(data.FAMILIES)
    cards={k:[q['name']for q in rows if q['family']==k]for k in keys}
    for k in keys:
        rng.shuffle(cards[k])
    order=[(k,cards[k][i]) for i in range(90) for k in rng.sample(keys,10)]
    s.check(st.key(order)=='ccc0ccba2b8d94263b27886f618ad844d85bdc6b73f2e63309cb6fadeb32e953','H order')
    return [k for _,k in order]


def arrangement(rows):
    native,family,packs,dropped,eligible=plan(rows)
    names=native_order(rows)
    present=[k for k in names if k in packs]
    all_perms=list(permutations(range(3)))
    mixed={}
    for f in sorted(data.FAMILIES):
        for c in 'FR':
            chunk=sorted((k for k in present if family[k]==f and packs[k]['type']==c),
                         key=lambda k:key('within',k))
            perm=sorted(all_perms,key=lambda t:key('perm',f,c,t))
            mixed.update({k:perm[i%6]for i,k in enumerate(chunk)})
    table=[]
    index={}
    for i,k in enumerate(names):
        if k in packs:
            for a in packs[k]['rows']:
                idx=len(table)
                index[k,a['stage']]=idx
                table.append(dict(id=idx,ordinal=900+3*i+a['stage'],family=family[k],**a))
        idx=len(table)
        index[k,3]=idx
        table.append(dict(id=idx,ordinal=i,stage=3,family=family[k],type='native',task=native[k]))
    schedules={}
    for arm in ('ordered','mixed'):
        steps=[]
        for part in range(4):
            if part==3:
                wave_list=[index[k,3]for k in names]
            else:
                ordered=sorted(present,key=lambda k:key('slot',part,k))
                wave_list=[index[k,part if arm=='ordered' else mixed[k][part]]for k in ordered]
            steps.append([wave_list[i:i+16]for i in range(0,len(wave_list),16)])
        schedules[arm]=steps
        s.check(sorted(k for phase in steps for wave in phase for k in wave)==list(range(len(table))),
                'multiplicity')
    s.check(len(native)==900 and len(table)==900+3*len(present) and len(set(q['ordinal']for q in table))==len(table),
            'exercise IDs')
    s.check(schedules['ordered'][3]==schedules['mixed'][3],'tail')
    for left,right in zip(schedules['ordered'],schedules['mixed'],strict=True):
        for lo,hi in zip(left,right,strict=True):
            labels=[table[i]['task']['source']for i in lo]
            s.check(labels==[table[i]['task']['source']for i in hi] and 0<len(labels)<=16 and
                    len(set(labels))==len(labels),'wave')
    stats=dict(eligible=dict(eligible),retained=len(present),details=dict(dropped),
               types=dict(Counter(p['type']for p in packs.values())),
               family={f:dict(Counter(v['type']for v in packs.values() if v['family']==f))for f in sorted(data.FAMILIES)},
               stage_mix=[dict(Counter(str(table[k]['stage'])for w in q for k in w))for q in schedules['mixed']],
               waves=[len(part)for part in schedules['ordered']],groups=len(table))
    return dict(rows=table,orders=schedules,stats=stats)


def build(h):
    req=proposal()
    s.check(st.key(req)==h and s.digest(data.SPLIT)==st.SPLIT_SHA and not os.path.lexists(ROOT),'request')
    s.ticket(ROOT/'registration.json',req)
    rows=data.bank('learn')
    item=arrangement(rows)
    s.check(s.READS=={s.TRAIN} and proposal()==req and len(rows)==900,'scope')
    digest=s.put(ROOT/'bank.json',item)
    seal=s.put(ROOT/'receipt.json',dict(reg=h,bank=digest,stats=item['stats']))
    print('sealed',digest,seal,item['stats']['retained'],flush=True)


if __name__=='__main__':
    mode,*args=sys.argv[1:]
    s.install('train' if mode=='build' else 'report')
    if mode=='preview':
        print(st.key(proposal()))
    else:
        s.check(mode=='build','operation')
        build(*args)
