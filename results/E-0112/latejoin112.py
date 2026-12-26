"""Exact issued training evidence, compare stored wrapper and static reservoir separately."""
import lateproof112 as lp
from lateproof112 import *
import latebase112,latefit112
PROOF=X/'checks/late-correspondence'/digest(Path(__file__))[:10]
def audited(k,res,draws=None):
    m,st,tape,info=res;b=m['identity']['budget'];ref=hpoint(k,b)
    prior,log=strict_ref(k,b)
    data=dict(history=digest(history_config(k).parent/'closed.json'),states={field:m['parts'][field]==ref['parts'][field] for field in ('net','adam')},
              draws=draws,weights=m['weights'],mismatch=tensor_diff(st['net'],prior['net']),net_exact=initial_weights(prior['net'])==m['weights'],
              wrappers=[type(a['net']).__name__ for a in (st,prior)],draw_ok=(ref['files']['draws.bin']==draws) if draws is not None else None)
    if log is not None:
        cur=[json.loads(l) for l in tape.splitlines()]
        require(len(cur)==len(log),'group count')
        pending=[]
        for r in cur:
            pending.extend(r['adv'])
            if r['applied']:
                require(r['applied']==len(r['norms'])==len(pending)//2,'fit updates')
                r['fit']=dict(groups=len(pending)//4,norms=r['norms'],nonzero_advantages=sum(a!=0. for a in pending))
                pending=[]
        require(not pending,'end')
        data['tape_changes']=dict(Counter(f for r,s in zip(cur,log,strict=True) for f in s if r.get(f)!=s[f]))
        data['queue_changes']=[n for n in prior['queue'] if n not in st['queue'] or fingerprint(st['queue'][n])!=fingerprint(prior['queue'][n])]
        require(set(st['queue'])==set(prior['queue']),'fields')
        a=prior['queue']['keys'];c=st['queue']['keys']
        data['static_pools']={n:dict(old=len(a[n]),new=len(c[n]),oldhash=fingerprint(a[n]),newhash=fingerprint(c[n])) for n in a if a[n]!=c[n]}
        changed={t for n in data['static_pools'] for t in (a[n]+c[n])}
        past=rows_of({**read(F/'train-pools.json'),**read(CASES)})
        active=bundle(LAYOUT,'A')[0]
        now=rows_of({**active['base'],**active['family']})
        data['issued_changed']=sum(now[r['task']]!=past.get(r['task']) for r in cur)
        data['issued_from_static']=sum(r['kind'] in data['static_pools'] for r in cur)
        data['shared_with_static']=sum(r['task'] in changed for r in cur)
        data['kinds']=dict(Counter(r['kind'] for r in cur))
        data['rng_changes']=[]
        for n,v in prior['rng'].items():
            old=st['rng']['random' if n=='shuffle' else n]
            if n=='numpy':old=(old[0],old[1].tolist(),*old[2:])
            if fingerprint(old)!=fingerprint(v):data['rng_changes'].append(n)
        data['end']=all(st['counters'][field]==v for field,v in ref['end'].items())
        data['history_state']=fingerprint(prior['history'])==m['parts']['history']
        data['literal_queue_match']=not data['queue_changes']
    if b==schedule()[k]['thresholds'][-1]:
        data['archival_mismatch']=tensor_diff(st['net'],archival(k))
        data['archival_weight']=initial_weights(archival(k))
    target=PROOF/k/str(b)
    save(target/'comparison.json',data)
    print(k,b,'E110',data['net_exact'],data['states']['adam'],'E103 | tensors changed |',len(data.get('archival_mismatch',{})),
          'other',data.get('tape_changes'),data.get('queue_changes'),data.get('rng_changes'),flush=True)
    require(not data['mismatch'] and data['net_exact'] and data['states']['adam'],'strict numerical difference')
    require(data['draw_ok']!=False,'indices')
    if log is not None:
        require(data['end'] and data['history_state'] and not any(data.get(t) for t in ('tape_changes','rng_changes')),'strict state')
        require(not set(data['queue_changes'])-{'keys'} and set(data['static_pools'])<={'short','6'} and not data['issued_changed'] and not data['issued_from_static'],'pool dependency')
    return data
def entry(k):
    save(PROOF/k/'registration.json',dict(validator=seal_code([Path(__file__),Path(lp.__file__)]),online=digest(Path(latebase112.__file__)),offline=digest(Path(latefit112.__file__)),
        ref=digest(history_config(k).parent/'closed.json'),config=digest(history_config(k)),plan=digest(LPLAN/'schedule.json')))
    with patch.object(latebase112,'check_history',audited),patch.object(latefit112,'check_history',audited):
        if 'settings' in schedule()[k]:control_online(k)
        else:training_control(k)
if __name__=='__main__':
    for k in sys.argv[1].split(','):entry(k)
