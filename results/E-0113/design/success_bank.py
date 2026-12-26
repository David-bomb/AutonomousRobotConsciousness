"""What evidence for self-imitation exists in completed courses? Read training records only."""
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
import re
import sys
import zlib

sys.path.insert(0,str(Path(__file__).resolve().parent))
from course_stats import BASE,raw,read,digest

TRAIN_SHA='d27c18c72bc38056257a63799e0a6e30cb84efc38620d72a0f2f1f3aca01c6e2'
SPLIT='24d5f1fc00f6dc9ea0a92331bbc07e64112ae16b49d4a88a35552f787bbc6b44'


def sources():
    source=BASE.parent/'E-0093/data/train.jsonl'
    assert source.resolve()==source
    pinned=source.read_bytes()
    assert digest(pinned)==TRAIN_SHA
    keys=set(read(BASE/'design/split.json',SPLIT)['panels']['learn'])
    rows={r['name']:r for r in map(json.loads,pinned.splitlines())if r['name'] in keys}
    assert set(rows)==keys and len(keys)==900 and len(set(x['family'] for x in rows.values()))==10
    return rows


def validated(level,row):
    s=level['grid']
    def cell(c):
        p,=[(x,y)for y,t in enumerate(s)for x,v in enumerate(t) if v==c]
        return list(p)
    assert row['a']==cell('A')and row['b']==cell('B')and row['fuel']==level['fuel']
    assert row['health']==level['health'] and row['direct']<=row['length'] and row['station']is None


def events(label,reg,complete,rows):
    assert re.fullmatch('[a-z0-9][a-z0-9_-]{1,46}',label) and len(reg)==64
    run=BASE/'runs'/label
    plan=read(run/'registration.json',reg)
    done=read(run/'complete.json',complete)
    assert plan['id']==label and plan['purpose']=='candidate' and plan['train']==TRAIN_SHA and plan['split']==SPLIT
    assert done['reg']==reg and done['terminal']and done['finished']==len(plan['recipe']['blocks'])
    link=reg
    seen={}
    for i,z in enumerate(plan['recipe']['blocks'],1):
        root=run/'blocks'/f'{i:04}'
        signature=raw(root/'COMMIT').decode('ascii')
        block=read(root/'receipt.json',signature)
        assert block['registration']==reg and block['previous']==link and block['block']==i
        link=signature
        wave_bytes=raw(root/'waves.z',block['files']['waves.z'])
        for line in zlib.decompress(wave_bytes).splitlines():
            wave=json.loads(line)
            for j,g in enumerate(wave['groups']):
                t=g['task']
                uid=t['source']
                assert uid in rows and len(g['rides'])==8
                if t['mode']!='native':
                    continue
                if uid not in seen:
                    validated(rows[uid],t)
                    seen[uid]=t
                assert seen[uid]==t
                assert g['issued']['request'] in ('native','retry','near','service')
                yield z['name'],wave['wave'],j,g
        raw(root/'receipt.json',signature)
        raw(root/'waves.z',block['files']['waves.z'])
    assert link==done['last']
    raw(run/'complete.json',complete)


def aggregate(records,names):
    counts=Counter()
    seen=set()
    primary=set()
    first=set()
    retry=set()
    successful=set()
    example={}
    solutions=defaultdict(set)
    for stage,wave,j,g in records:
        t=g['task']
        k=t['source']
        if k not in names:
            continue
        seen.add(k)
        request=g['issued']['request']
        if request=='native':
            primary.add(k)
        counts['issued_'+request]+=1
        counts['groups']+=1
        values={r['actual_return'] for r in g['rides']}
        ok=[bool(r['success'])for r in g['rides']]
        counts['groups_failed' if not any(ok) else
               'groups_variable' if len(values)>1 else 'groups_flat_win']+=1
        counts['groups_mixed']+=int(any(ok)and not all(ok))
        for n,r in enumerate(g['rides']):
            counts['rides']+=1
            if not r['success']:
                continue
            assert r['steps']==len(r['commands'])>=t['length']
            counts['wins']+=1
            successful.add(k)
            if request=='native':
                first.add(k)
            if request=='retry':
                retry.add(k)
            counts['success_steps']+=r['steps']
            solutions[k].add(digest(r['commands'].encode('ascii')))
            priority=(r['steps'],wave,j,n)
            if k not in example or priority<example[k][0]:
                example[k]=(priority,t,r)
    assert counts['groups_failed']+counts['groups_variable']+counts['groups_flat_win']==counts['groups']
    exits=Counter()
    for _,t,r in example.values():
        assert r['steps']>=t['length']
        counts.update(selected_actions=r['steps'],selected_bumps=r['bumps'],selected_revisits=r['repeats'],
            selected_both=int(r['repairs']>0 and r['refuels']>0),
            optimal_examples=int(t['length']==r['steps']),within_one_examples=int(r['steps']<=t['length']+1),
            selected_clean=int(r['bumps']==0 and r['repeats']==0),selected_long=int(r['steps']>=512))
        for step,kind in r['services']:
            if step<r['steps']:
                exits[kind+':'+r['commands'][step]]+=1
                counts['exit_actions']+=1
        if r['services']:
            counts['examples_with_service']+=1
            counts['actions_after_first_service']+=r['steps']-r['services'][0][0]
    return dict(counts=counts,eligible=len(names),shown=len(seen),regular_shown=len(primary),ever_won=len(successful),
                won_fraction_shown=len(successful)/len(seen) if seen else None,won_fraction_900=len(successful)/900,
                with_regular_success=len(first),with_retry_success=len(retry),only_retry=len(retry-first),
                different_solutions=sum(len(v)>1 for v in solutions.values()),exit_commands=exits)


def examine(label,reg,complete,rows):
    records=list(events(label,reg,complete,rows))
    by_family=defaultdict(set)
    lengths=defaultdict(set)
    needed=defaultdict(set)
    actual=defaultdict(set)
    for k,r in rows.items():
        by_family[r['family']].add(k)
    won=set()
    for _,_,_,g in records:
        t=g['task']
        k=t['source']
        d=t['direct']
        actual['detour'if t['length']>d else 'on_path'if d>min(t['fuel'],2*t['health'])else 'optional'].add(k)
        lower=('F'if d>t['fuel']else '')+('R'if d>2*t['health']else '')
        needed[lower or 'neither'].add(k)
        lengths[next(v for v in (16,32,48,64,96,128,256,1024) if t['length']<=v)].add(k)
        if any(r['success']for r in g['rides']):
            won.add(k)
    def split(sets):
        return {k:aggregate(records,v)for k,v in sets.items()}
    total=aggregate(records,rows.keys())
    assert len(won)==total['ever_won']
    stages={k:aggregate([r for r in records if r[0]==k],rows.keys())for k in sorted({r[0]for r in records})}
    out=dict(id=label,registration=reg,complete=complete,overall=total,stages=stages,need=split(needed),
             family=split(by_family),skill=split(actual),length_bin_upper=split(lengths))
    for key in ('family','need','skill','length_bin_upper'):
        assert sum(v['ever_won']for v in out[key].values())==len(won)
    return out,won


def inspect(inputs):
    bank=sources()
    report=[]
    success=[]
    for label,reg,h in inputs:
        info,keys=examine(label,reg,h,bank)
        success.append(keys)
        report.append(info)
        print(label,info['overall']['shown'],info['overall']['ever_won'],info['overall']['counts'])
    return dict(code=digest(Path(__file__).read_bytes()),reader=digest(Path(__file__).with_name('course_stats.py').read_bytes()),
                train=TRAIN_SHA,split=SPLIT,members=report,
                selection='Within each participant, shortest observed success per original map. Ties by wave, group, episode.',
                independent_panels='Only learn. Native appearances include retries. Per-type buckets derived on shown maps.',
                union=len(set.union(*success)),common=len(set.intersection(*success)),
                participant_counts=dict(Counter(sum(k in a for a in success)for k in bank)))


if __name__=='__main__':
    if not __debug__:
        raise ValueError('checks required')
    mode,*args=sys.argv[1:]
    assert mode in ('progress','save') and args and len(args)%3==0
    triples=list(zip(args[0::3],args[1::3],args[2::3],strict=True))
    assert len({x[0]for x in triples})==len(triples)
    report=inspect(triples)
    print('union',report['union'],'common',report['common'])
    if mode=='save':
        assert [t[0]for t in triples]==['course-96201','course-96202','course-96203']
        target=BASE/'reports/success-bank-A.json'
        assert target.resolve()==target and not os.path.lexists(target)
        payload=json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        with target.open('xb')as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        assert raw(target)==payload
        print('saved',digest(payload))
