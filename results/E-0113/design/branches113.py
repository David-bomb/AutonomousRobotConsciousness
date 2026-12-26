"""Coverage of divergent actions actually sampled within a single GRPO group on learn.
Only equal tasks with identical command prefixes. No cross-products of the eight outcomes.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from itertools import pairwise
from pathlib import Path
import json
import math
import os
import sys
import zlib

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import scope113 as s
import practice113 as pr
import session113 as st
import corpus113 as data

VERSION='branch-pairs-1'


def settings(run,reg,complete,proof):
    base=pr.details(run,reg,complete,proof)
    return dict(source={k:v for k,v in base.items() if k not in ('selection','eligibility')},version=VERSION,
                methods=s.sources('design/branches113','compare113'),prefix='all divergent prefixes, same group',
                key='full task record and command prefix',unit='one unique state per task and prefix',
                opposition='one action with only success versus one with only failures within group',
                selection='largest minimum number of occurrences, total count, then first witness',
                tie='earlier occurrence in the group then in the tape; no action sorting',
                physical='full exact replay of both witnesses',
                conflict='opposite outcome among groups with a fork at exactly this prefix')


def branches(rows):
    outcomes={}
    for t in rows:
        word=t['commands']
        s.check(isinstance(word,str) and word and set(word)<=set('01234567') and len(word)==t['steps']
                and math.isfinite(t['actual_return']) and t['success']==(t['status']=='SUCCESS')
                and (.85<=t['actual_return']<=1 if t['success']else t['actual_return']==0),'invalid row')
        identity=(t['success'],t['status'],t['actual_return'])
        s.check(outcomes.setdefault(word,identity)==identity,'same actions but inconsistent terminal')
    words=sorted(outcomes)
    forks=set()
    for a,b in pairwise(words):
        j=next((i for i,(u,v) in enumerate(zip(a,b))if u!=v),None)
        s.check(j is not None,'terminal command string cannot be a proper prefix')
        forks.add(a[:j])
    s.check(len(forks)<=len(rows)-1,'fork count')
    for prefix in sorted(forks,key=lambda v:(len(v),v)):
        counts={}
        first={}
        n=len(prefix)
        for i,t in enumerate(rows):
            if t['commands'].startswith(prefix):
                a=t['commands'][n]
                counts.setdefault(a,[0,0])[int(t['success'])]+=1
                first.setdefault(a,i)
        assert len(counts)>=2
        yield prefix,counts,first


def evidence(task,rows,prefix,counts,first,loc):
    wins=[k for k,(f,w)in counts.items() if w and not f]
    fails=[k for k,(f,w)in counts.items() if f and not w]
    mixed=any(w and f for f,w in counts.values())
    tags=['branch']
    if mixed:tags.append('mixed')
    if not any(v[1]for v in counts.values()):tags.append('all_failed')
    if not any(v[0]for v in counts.values()):tags.append('all_succeeded')
    if not wins or not fails:
        return None,tags
    good=max(wins,key=lambda k:counts[k][1])
    bad=max(fails,key=lambda k:counts[k][0])
    i,j=first[good],first[bad]
    pos,neg=rows[i],rows[j]
    s.check(pos['success'] and not neg['success']and .85<=pos['actual_return']<=1 and neg['actual_return']==0,
            'invalid evidence')
    x,y=counts[good][1],counts[bad][0]
    tags+=['usable']
    if min(x,y)>=2:tags.append('twice')
    return dict(task=task,prefix=prefix,positive=good,negative=bad,source=[*loc,i,j],
                counts=counts,merit=[min(x,y),x+y],reward=pos['actual_return'],
                witnesses=[pos,neg],n=len(prefix)),tags


def trace(maps,item):
    from lessons113 import Ride
    from lessons113 import MOVES
    moves=tuple(m.value for m in MOVES)
    def outcome(view,a,previous):
        x,y=view.position
        def free(dx,dy):
            return view.window[1+dy][1+dx]!='#'
        def ok(dx,dy):
            return free(dx,dy) and free(dx,0) and free(0,dy)
        dx,dy=moves[int(a)]
        n=sum(ok(*q)for q in moves)
        if not ok(dx,dy):
            return 'hit',n
        if (x+dx,y+dy)==previous:
            return ('only_back'if n==1 else 'optional_back'),n
        return ('enter_'+view.window[dy+1][dx+1] if view.window[dy+1][dx+1] in 'FR'else 'other'),n
    q=item['task']
    m=maps[q['source']]
    task=m.restore(q)
    seq=item['prefix']
    reports=[]
    s.check(item['positive']!=item['negative'] and item['n']==len(seq),'fork')
    for name,raw in zip(('positive','negative'),item['witnesses'],strict=True):
        s.check(raw['commands'].startswith(seq+item[name]) and raw['success']==(name=='positive'),
                'wrong witness')
        ride=Ride(None,task,exact=True)
        previous=None
        for ch in seq:
            at=ride.view().position
            s.check(not ride.step(int(ch)),'early terminal')
            if ride.view().moved:
                previous=at
        v=ride.view()
        a=item[name]
        label,n=outcome(v,a,previous)
        on=v.memory[v.position[1]][v.position[0]]
        service=bool(ride.services)
        close=service and len(seq)-ride.services[-1][0]<=2
        ride.step(int(a))
        s.check((label!='hit')==bool(ride.view().moved),'inconsistent local decision')
        for ch in raw['commands'][len(seq)+1:]:
            ride.step(int(ch))
        s.check(s.pack(ride.record())==s.pack(raw),'inconsistent witness result')
        reports.append((v,n,on,service,close,label))
    p,b=reports
    s.check(p[:5]==b[:5],'input mismatch')
    return dict(degree=p[1],on=p[2]if p[2]in 'FR'else '-',serviced=p[3],after=p[4],good=p[5],bad=b[5])


def count_items(rows):
    keys=Counter()
    by_map=Counter()
    for v in rows:
        before=len(v['prefix'])
        t=v['task']
        z=v['trace']
        keys.update(n=1,start=int(before==0),first_three=int(before<3),one_way=int(z['degree']==1),
                    alternative=int(z['degree']>1),twice=int(v['merit'][0]>=2),
                    mixed=int(any(f and w for f,w in v['counts'].values())),
                    on_station=int(z['on']!='-'),after_service=int(z['after']),has_service=int(z['serviced']),
                    either_hit=int('hit'in(z['bad'],z['good'])),
                    hit_failure=int(z['bad']=='hit'),hit_success=int(z['good']=='hit'),
                    two_feasible=int('hit'not in(z['bad'],z['good'])),
                    conflict_among_forks=int(v['conflict']))
        keys[z['good']+'__'+z['bad']]+=1
        stable=not v['conflict']
        supported=v['merit'][0]>=2
        keys.update(no_conflict=int(stable),supported_clean=int(stable and supported),
                    supported_clean_later=int(stable and supported and before>=3),
                    supported_clean_feasible=int(stable and supported and 'hit'not in(z['good'],z['bad'])),
                    after_first_three=int(before>=3),only_back_failure=int(z['bad']=='only_back'),
                    only_back_success=int(z['good']=='only_back'))
        by_map[t['source']]+=1
    keys.update(maps=len(by_map),tasks=len({s.pack(q['task'])for q in rows}))
    return dict(keys)


def build(run,reg,complete,proof):
    pr.attestation(run,reg,complete,proof)
    chain=st.inspect_chain(run,reg,check_tapes=True)
    final=s.read(run/'complete.json')
    s.check(s.digest(run/'complete.json')==complete and final['reg']==reg and final['terminal'] and
            len(chain)==final['finished']==54 and chain[-1][0]==final['last'],'incomplete')
    from lessons113 import Map
    maps={v['name']:Map(v)for v in data.bank('learn')}
    records={};all_prefixes={};raw=Counter()
    for i,(_,receipt) in enumerate(chain,1):
        path=st.stage(run,i)/'waves.z'
        signature=receipt['files']['waves.z']
        blob=path.read_bytes()
        s.check(s.sha(blob)==signature,'tape')
        for raw_wave in zlib.decompress(blob).splitlines():
            wave=json.loads(raw_wave)
            for j,g in enumerate(wave['groups']):
                task=g['task']
                s.check(task['source']in maps and len(g['rides'])==8,'not learn')
                raw.update(groups=1,rides=len(g['rides']))
                for seq,counts,first in branches(g['rides']):
                    node,tags=evidence(task,g['rides'],seq,counts,first,[i,wave['wave'],j])
                    raw.update(tags)
                    key=(s.pack(task),seq)
                    overall=all_prefixes.setdefault(key,{})
                    for a,(f,w)in counts.items():
                        totals=overall.setdefault(a,[0,0])
                        totals[0]+=f
                        totals[1]+=w
                    if node and (key not in records or records[key]['merit']<node['merit']):
                        node['tape']=signature
                        records[key]=node
    s.check(raw['groups']==final['counts']['groups']==13824 and raw['rides']==110592,'wrong budget')
    for k,v in records.items():
        v['all_branches']=all_prefixes[k]
        v['conflict']=bool(v['all_branches'][v['positive']][0] or v['all_branches'][v['negative']][1])
        v['trace']=trace(maps,v)
        v['witness_signatures']=[s.sha(s.pack(t))for t in v.pop('witnesses')]
    rows=list(records.values())
    raw['unique_branches']=len(all_prefixes)
    special={'native':[v for v in rows if v['task']['mode']=='native'],
             'other':[v for v in rows if v['task']['mode']!='native']}
    return rows,dict(raw=dict(raw),all=count_items(rows),
                    by_source={k:count_items(subset)for k,subset in special.items()})


def directory(label):
    return s.native(pr.entries(label)/VERSION)


def release(label,reg,complete,claim,proof='none'):
    run=st.directory(label)
    dest=directory(label)
    plan=settings(run,reg,complete,proof)
    key=st.key(plan)
    s.check(not os.path.lexists(dest),'prior release')
    if claim=='preview':
        s.check(not s.READS,'preview read')
        print(key)
        return
    s.check(claim==key and s.ticket(dest/'registration.json',plan)==key,'wrong assignment')
    rows,counts=build(run,reg,complete,proof)
    raw=s.pack(rows)
    h=s.put(dest/'pairs.z',zlib.compress(raw,6))
    s.check(s.digest(dest/'pairs.z')==h and zlib.decompress((dest/'pairs.z').read_bytes())==raw and
            len(rows)==len({(s.pack(p['task']),p['prefix'])for p in rows}) and
            s.READS=={s.TRAIN}and settings(run,reg,complete,proof)==plan,'seal')
    att=dict(registration=key,compressed=h,records=s.sha(raw),counts=counts)
    print('verified',s.put(dest/'verified.json',att),len(rows),flush=True)


if __name__=='__main__':
    s.install('train')
    release(*sys.argv[1:])
