"""Rebuild goal-conditioned demonstrations from native rollouts of one A course."""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
import hashlib
import json
import os
import sys
import zlib

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import scope113 as s
import corpus113 as data
import session113 as st
import practice113 as pr

HORIZON=128
QUOTA=6
BINS=('F-near','F-far','R-near','R-far','turn-near','turn-far')
VERSION='first-hit-v1'


def gap(n):
    return 'near' if 1<=n<=3 else 'far' if 6<=n<=24 else 'other'


def observe(level,commands):
    """Map each first ordinary arrival to events in the actual prefix, with no counterfactual action."""
    from maze.grid import destination,cell
    from lessons113 import MOVES
    p=level.start
    visited={p}
    moves=[]
    service=None
    corner=None
    for t,command in enumerate(commands[:HORIZON],1):
        s.check(command in '01234567','move')
        m=MOVES[int(command)]
        nxt=destination(level.grid,p,m)
        if nxt is None:
            continue
        last=moves[-1] if moves else None
        moves.append((t,nxt,m))
        if last and m!=last[2]:
            before=level.start if len(moves)==2 else moves[-3][1]
            kind='return' if nxt==before else 'turn'
            if kind=='turn':
                # The local window at the actual decision, used only for bucketing.
                degree=sum(destination(level.grid,p,act)is not None for act in MOVES)
                if degree==2:
                    corner=(len(moves)-1,t)
        token=cell(level.grid,*nxt)
        if token in 'FR':
            service=(token,len(moves),t,p,m)
        if token=='.' and nxt not in visited and nxt!=level.goal:
            flags=[]
            if service:
                symbol,j,arrival,prev,inward=service
                departure=moves[j]
                typ='return' if departure[1]==prev else 'straight' if departure[2]==inward else 'turn'
                flags.append(dict(event=symbol,mode=typ,pivot=arrival-1,after=departure[0]-1,
                                  distance=len(moves)-j,band=gap(len(moves)-j)))
            if corner:
                j,turn=corner
                flags.append(dict(event='turn',mode='turn',pivot=turn-1,after=turn-1,
                                  distance=len(moves)-j,band=gap(len(moves)-j)))
            radius=max(abs(a-b)for a,b in zip(nxt,level.start))
            yield dict(b=nxt,n=t,nmove=len(moves),radius=radius,flags=flags)
        p=nxt
        visited.add(p)
        if p==level.goal:
            s.check(t==len(commands),'initial B crossed')
            break


def choose(best):
    # At most one entry per reached coordinate. Favour the more distant of two anchors.
    candidates=sorted(best.values(),key=lambda x:(-x['radius'],x['n'],x['b'][1],x['b'][0],x['loc']))
    selected=[]
    taken=set()
    def add(bucket,match):
        if len(selected)==QUOTA:
            return
        for r in candidates:
            if r['b'] in taken:
                continue
            flag=match(r)
            if flag is not None:
                taken.add(r['b'])
                selected.append(dict(r,bucket=bucket,focus=flag))
                break
    add('service-return',lambda r:next((q for q in r['flags']if q['event']in ('F','R') and
                    q['mode']=='return' and q['band'] in ('near','far')),None))
    for tag in BINS:
        if any(v['focus']['event']+'-'+v['focus']['band']==tag for v in selected):
            continue
        add(tag,lambda r:next((q for q in r['flags']if q['event']+'-'+q['band']==tag),None))
    add('farthest',lambda r:{})
    for _ in range(QUOTA):
        add('other',lambda r:{})
    s.check(len(selected)==len(taken)==min(len(best),QUOTA),'quota')
    return selected


def count(counter,r):
    counter['prefixes']+=1
    counter['commands']+=r['n']
    counter['moves']+=r['nmove']
    for flag in r['flags']:
        k=flag['event']
        counter[k+'-'+flag['band']]+=1
        if k in ('F','R'):
            counter[k+'-out-'+flag['mode']]+=1


def update(best,r):
    old=best.get(r['b'])
    if old is None or (r['n'],r['loc'])<(old['n'],old['loc']):
        best[r['b']]=r


def collect(parent,reg,complete,maps,proof='none'):
    pr.attestation(parent,reg,complete,proof)
    chain=st.inspect_chain(parent,reg,check_tapes=True)
    done=s.read(parent/'complete.json')
    s.check(s.digest(parent/'complete.json')==complete and done['reg']==reg and done['terminal']
            and len(chain)==done['finished']==54 and done['last']==chain[-1][0],'unfinished parent')
    grouped=defaultdict(dict)
    raw_counts=defaultdict(Counter)
    won=set()
    appeared=set()
    native=Counter()
    for i,(_,receipt) in enumerate(chain,1):
        path=st.stage(parent,i)/'waves.z'
        raw=path.read_bytes()
        signature=receipt['files']['waves.z']
        s.check(s.sha(raw)==signature,'tape')
        for line in zlib.decompress(raw).splitlines():
            wave=json.loads(line)
            for j,group in enumerate(wave['groups']):
                task=group['task']
                if task['mode']!='native':
                    continue
                name=task['source']
                world=maps[name]
                s.check(s.pack(world.task().record())==s.pack(task) and len(group['rides'])==8,'task')
                if group['issued']['request']=='native':
                    appeared.add(name)
                target=grouped[name]
                for k,r in enumerate(group['rides']):
                    native.update(n=1,steps=r['steps'],wins=r['success'])
                    if r['success']:
                        won.add(name)
                    for hit in observe(world.level,r['commands']):
                        count(raw_counts[name],hit)
                        b=hit['b']
                        if b not in target or hit['n']<target[b]['n']:
                            update(target,dict(hit,stamp=signature,loc=(i,wave['wave'],j,k),episode=r))
    s.check(set(maps)==appeared==set(grouped) and len(maps)==900,'missing exposure')
    return grouped,raw_counts,won,native

def variant(world,end):
    x,y=end
    L=world.level
    s.check(end not in (L.start,L.goal) and L.grid[y][x]=='.','not a first free goal')
    return world.altered('reached',L.start,end,L.fuel,L.health)


def rebuild(world,r):
    from lessons113 import Ride
    from navigator113 import encode
    end=tuple(r['b'])
    old=world.task()
    task=variant(world,end)
    new=task.level
    L=old.level
    s.check((new.fuel,new.health,new.start)==(L.fuel,L.health,L.start) and
            new.goal==end and new.grid[L.goal[1]][L.goal[0]]=='.' and
            all(c==u or (x,y)in (end,L.goal) for y,(line,line2)in enumerate(zip(L.grid,new.grid,strict=True))
                for x,(c,u)in enumerate(zip(line,line2,strict=True))),'different map')
    a,b=Ride(None,old,exact=True),Ride(None,task,exact=True)
    commands=r['commands']
    s.check(len(commands)==r['n']<=HORIZON,'length')
    obs=hashlib.sha256()
    in_window=False
    for t,ch in enumerate(commands,1):
        s.check(ch in '01234567' and b.env.position!=end,'earlier goal')
        v=b.view()
        digest_view(obs,encode(v),int(ch))
        if r['focus'] and t-1==r['focus']['after']:
            in_window=any('B'in line for line in v.window)
        final=t==len(commands)
        before=a.step(int(ch))
        after=b.step(int(ch))
        s.check((final or not before) and after==final and a.env.position==b.env.position
                and a.env.moved==b.env.moved and a.env.fuel==b.env.fuel and a.env.health==b.env.health,
                'prefix changed')
    actual=b.record()
    s.check(a.env.position==b.env.position==end and a.services==b.services and
            s.pack(b.services)==s.pack(r['events']) and actual['success'] and
            actual['bumps']==len(commands)-r['nmove'] and .85<=actual['actual_return']<=1,
            'incorrect witness')
    focus=r['focus']
    if focus:
        pivot=focus['pivot']
        end_action=focus['after']
        # Two actions before entry, entry and three following commands. If a collision
        # delays actual departure, count the eventually successful exit as well.
        zone=sorted(set(range(max(0,pivot-2),min(len(commands),pivot+4)))|{end_action})
    else:
        zone=[]
    return dict(name=world.name,witness=r,task=task.record(),ride=actual,obs=obs.hexdigest(),
                in_window=in_window,zone=zone)


def digest_view(stream,features,act):
    # All features returned by navigator.encode, no hidden state.
    import struct
    grid,geom,window,posts=features
    stream.update(struct.pack('<11hB',*geom,act))
    stream.update(grid.tobytes())
    stream.update(window.tobytes())
    stream.update(posts.astype('<i2',copy=False).tobytes())


def details(parent,reg,complete,proof='none'):
    return dict(approach=VERSION,source=pr.details(parent,reg,complete,proof),
                auxiliary=s.sources('design/relabel113','design/relabel_check113','compare113'),
                horizon=HORIZON,quota=QUOTA,priority=['service-return',*BINS,'farthest','other'],
                selection='first arrival in original native tape, minimum commands then block/wave/group/member',
                eligibility='ordinary reached cells only, preserve start, resources, every command and service',
                scoring='recompute success and terminal return through a separate Environment')


def inventory(name):
    return s.native(s.HERE/'practice'/st.naming(name)/VERSION)


def release(label,reg,complete,claim,proof='none'):
    from lessons113 import Map
    parent=st.directory(label)
    intent=details(parent,reg,complete,proof)
    dest=inventory(label)
    key=st.key(intent)
    s.check(not os.path.lexists(dest),'prior inventory')
    if claim=='preview':
        print(key)
        return
    s.check(key==claim and s.ticket(dest/'registration.json',intent)==key,'registration')
    bank=data.bank('learn')
    families={v['name']:v['family']for v in bank}
    maps={r['name']:Map(r)for r in bank}
    grouped,full,won,native=collect(parent,reg,complete,maps,proof)
    records=[]
    counts={k:Counter()for k in ('before','unique','kept')}
    buckets=Counter()
    sources=defaultdict(Counter)
    for name in sorted(maps):
        world=maps[name]
        unique=grouped[name]
        keep=choose(unique)
        for stage,rows in [('before',None),('unique',unique.values()),('kept',keep)]:
            one=Counter()
            if rows is None:
                one.update(full[name])
            else:
                for row in rows:
                    count(one,row)
            one.update(maps=int(one['prefixes']>0),from_unsolved=int(name not in won and one['prefixes']>0),
                       maps_F_return=int(one['F-out-return']>0),maps_R_return=int(one['R-out-return']>0),
                       maps_F=int(any(one['F-'+t]for t in ('near','other','far'))),
                       maps_R=int(any(one['R-'+t]for t in ('near','other','far'))))
            counts[stage].update(one)
        sources[families[name]].update(n=1,original=int(name in won),additional=int(name not in won and bool(keep)),
                                     covered=int(bool(keep)),prefixes=len(keep))
        for r in keep:
            episode=r.pop('episode')
            r.update(commands=episode['commands'][:r['n']],events=[e for e in episode['services']if e[0]<=r['n']])
            chosen=rebuild(world,r)
            records.append(chosen)
            buckets[r['bucket']]+=1
            counts['kept'].update(focus=int(bool(chosen['zone'])),visible=int(chosen['in_window']),
                                  optimal=int(chosen['ride']['steps']==chosen['task']['length']),
                                  with_service=int(bool(chosen['ride']['services'])))
    s.check(len(records)==counts['kept']['prefixes']==sum(buckets.values()) and
            len(sources)==10 and all(v['n']==90 for v in sources.values()) and
            len({(v['name'],tuple(v['task']['b'])) for v in records})==len(records)
            and all(counts['before'][k]>=counts['unique'][k]>=counts['kept'][k]
                    for k in ('prefixes','maps','maps_F','maps_R','maps_F_return','maps_R_return')),
            'coverage mismatch')
    s.check(s.READS=={s.TRAIN} and intent==details(parent,reg,complete,proof),'scope or code changed')
    raw=s.pack(records)
    bank_hash=s.put(dest/'records.z',zlib.compress(raw,6))
    s.check(zlib.decompress((dest/'records.z').read_bytes())==raw,'record verification')
    doc=dict(registration=key,compressed=bank_hash,records=s.sha(raw),native=native,
             maps_won=len(won),coverage=counts,events=buckets,families=sources)
    stamp=s.put(dest/'verified.json',doc)
    print('verified',stamp,counts['kept'],buckets,flush=True)


if __name__=='__main__':
    s.install('test')
    release(*sys.argv[1:])
