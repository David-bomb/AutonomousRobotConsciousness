"""Aggregate prior receipts only. No model or trajectory generation."""
import json
import math
import statistics
import sys
import zlib
from collections import Counter,defaultdict

import scope113 as s
import session113 as st
import score113 as score


def compare(rows,reference):
    old={r['name']:r for r in reference}
    current={r['name']:r for r in rows}
    s.check(old.keys()==current.keys() and len(rows)==len(current)==len(reference),'comparison panel')
    a={k for k,r in old.items()if r['success']}
    b={k for k,r in current.items()if r['success']}
    return dict(before=len(a),now=len(b),gained=sorted(b-a),lost=sorted(a-b),kept=len(a&b),
                identical=sum(current[k]['commands']==old[k]['commands']for k in old),
                changed_start=sum(current[k]['commands'][0]!=old[k]['commands'][0]for k in old))


def summary(rows):
    ok=[r for r in rows if r['success']]
    reached=[r for r in rows if r['refuels']+r['repairs']>0]
    both=[r for r in rows if r['refuels']>0 and r['repairs']>0]
    return dict(n=len(rows),wins=len(ok),steps=sum(r['steps']for r in rows),
                reward=math.fsum(r['actual_return']for r in rows),status=dict(Counter(r['status']for r in rows)),
                service=len(reached),service_wins=sum(int(r['success'])for r in reached),
                both=len(both),both_wins=sum(int(r['success'])for r in both),
                bumps=sum(r['bumps']for r in rows),repeat_moves=sum(r['repeats']for r in rows),
                diagonals=sum(r['diagonal']for r in rows),diagonal_moves_on_wins=sum(r['diagonal']for r in ok),
                optimal=sum(r['steps']==r['shortest']for r in ok),
                optimal_steps=sum(r['shortest']for r in ok),winning_steps=sum(r['steps']for r in ok))


def grouped(rows,by):
    batches=defaultdict(list)
    for r in rows:
        batches[by(r)].append(r)
    return {g:summary(v) for g,v in sorted(batches.items())}


def schedule(run,plan,chain):
    history=defaultdict(list)
    for k,(_,item) in enumerate(chain,1):
        stage=plan['recipe']['blocks'][k-1]['name']
        path=st.stage(run,k)/'waves.z'
        s.check(s.digest(path)==item['files']['waves.z'],'different train trace')
        history[stage].extend(json.loads(x) for x in zlib.decompress(path.read_bytes()).splitlines())
    reports=[]
    for stage,waves in history.items():
        groups=[r for row in waves for r in row['groups']]
        episodes=[r for g in groups for r in g['rides']]
        service=[r for r in groups if r['issued']['request']=='service']
        angles=Counter()
        for g in service:
            t=g['task']
            if t['station'] is None:
                continue
            dx,dy=(a-b for a,b in zip(t['b'],t['station'],strict=True))
            angles[(round(math.atan2(dy,dx)*4/math.pi))%8]+=1
        retries=[g for g in groups if g['issued']['request']=='retry']
        out=st.tape_summary(waves)
        events=Counter()
        following=Counter()
        attempts=Counter()
        successful=Counter()
        for g in service:
            if g['task']['station'] is None:
                continue
            intended=g['issued']['symbol']
            for r in g['rides']:
                kinds=set()
                for step,kind in r['services']:
                    events[kind]+=1
                    kinds.add(kind)
                    command=r['commands'][step] if step<len(r['commands']) else 'end'
                    following[kind+':'+command]+=1
                if intended in kinds:
                    attempts[intended]+=1
                    successful[intended]+=int(r['success'])
        used=[w['update']for w in waves if w['update']['updates']]
        tested=[u['initial_logp_error']for u in used if 'initial_logp_error'in u]
        out.update(stage=stage,asked=Counter(g['issued']['request']for g in groups),
            retries=sum('radius' not in g['issued'] for g in retries),
            retry_wins=sum(v['success'] for g in retries if 'radius'not in g['issued'] for v in g['rides']),
            assigned_station_goal_sectors=dict(angles),service_tasks=sum(angles.values()),
            service_fallback=len(service)-sum(angles.values()),
            services_in_service_tasks=dict(events),next_command_after_any_station=dict(following),
            rides_with_required_type_at_any_station=dict(attempts),
            wins_with_required_type_at_any_station=dict(successful),
            stations_requested=Counter(g['issued']['symbol']for g in service),
            largest_informative_batch=max(v['update']['used']for v in waves),
            waves_with_updates=len(used),tested_waves=len(tested),
            old_policy_error=max(tested,default=None),
            mean_wave_loss=statistics.fmean(u['loss']for u in used)if used else None,
            mean_clip=statistics.fmean(u['clipped']for u in used)if used else None)
        s.check(out['n']==len(episodes),'volume')
        reports.append(out)
    return reports


def evidence(label,reg,dev):
    run=st.directory(label)
    root=score.scores(run)
    proof=root/'dev/verified.json'
    s.check(s.digest(proof)==dev,'receipt')
    verified=s.read(proof)
    plan,chain=score.validate(run,reg)
    selected=verified['ref']
    nom=score.nomination(run,reg,plan,chain)
    s.check(nom==s.read(root/'nomination.json') and selected==nom['selected']
            and s.digest(root/'nomination.json')==verified['proof'] and verified['reg']==reg
            and verified['control']==plan['control'],
            'nomination')
    result=root/'dev/outcomes.json'
    doc=score.verify_record(result,reg,selected,'dev',s.DEV_SHA)
    s.check(verified['external']==score.external(run,reg,plan,selected,'dev',verified['proof'],result.parent),
            'external claim')
    s.check(s.digest(result)==verified['result'] and doc['totals']['success']==verified['success']
            and verified['commands']==doc['totals']['steps'] and doc['logits']==verified['logits']
            and s.read(root/'dev/issued.json')['proof']==verified['proof'],'dev binding')
    checked=[]
    previous=None
    for row in nom['rows']:
        source=root/'monitor'/row['net']/'outcomes.json'
        raw=s.native(source).read_bytes()
        s.check(s.sha(raw)==row['result'],'monitor outcome hash')
        current=json.loads(raw)['traces']
        checked.append(dict(block=row['block'],net=row['net'],summary=summary(current),
                            changes=compare(current,previous)if previous else None))
        previous=current
    return (dict(id=label,reg=reg,seed=plan['seed'],complete=s.digest(run/'complete.json'),
                counts=chain[-1][1]['counts'],monitor=checked,selected=selected,proof=verified,
                history=schedule(run,plan,chain)),doc['traces'])


def report(identifier,args):
    name=st.naming(identifier)
    s.check(args and len(args)%3==0,'expected (id,registration,dev receipt) triples')
    panel=json.loads(s.data(s.LABELS))
    distances=panel['distances']
    previous=json.loads(s.data(s.M1))
    s.check(panel['dev']==s.DEV_SHA and not panel['disagreements'] and
            Counter(v[2]for v in distances.values())==dict(detour=8,on_path=77,optional=15) and
            sum(r['success']for r in previous)==50 and sum(r['steps']for r in previous)==9975,'reference')
    collection=[]
    all_rows={}
    for j in range(0,len(args),3):
        item,rows=evidence(*args[j:j+3])
        s.check(item['id'] not in all_rows and
                all([r['direct'],r['shortest']]==distances[r['name']][:2]for r in rows),'label identity')
        service=lambda r:distances[r['name']][2]
        item.update(dev=summary(rows),families=grouped(rows,lambda r:r['family']),
                    services=grouped(rows,service),archive=compare(rows,previous),
                    comparisons={k:compare(rows,v) for k,v in all_rows.items()})
        all_rows[item['id']]=rows
        collection.append(item)
    scores=[item['dev']['wins']for item in collection]
    outcome=dict(code=s.sources('report113'),m1=s.M1_SHA,labels=s.LABEL_SHA,
                 members=collection,scores=scores,median=statistics.median(scores),
                 at_least_50=sum(n>=50 for n in scores),range=[min(scores),max(scores)])
    s.check(s.READS=={s.LABELS,s.M1},'unexpected read')
    file=s.HERE/'reports'/(name+'.json')
    print(s.put(file,outcome),scores,'median',outcome['median'],'threshold',outcome['at_least_50'])


if __name__=='__main__':
    s.install('report')
    report(sys.argv[1],sys.argv[2:])
