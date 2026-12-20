"""H-01 final results at the two input checkpoints. Old weights are isolated comparators only."""
from matchedpair112 import *
import online112 as metrics
LOCATE=X/'checks/roots'/digest(Path(__file__))[:10]
def behavior(records):
    return dict(episodes=len(records),wins=sum(x['success'] for x in records),steps=sum(x['steps'] for x in records),
                starts=Counter(x['commands'][0] for x in records),directions=Counter(''.join(x['commands'] for x in records)),
                bumps=sum(x['bumps']for x in records),rewards=sum(x['actual_return']for x in records))
def score_root():
    setup()
    root=LOCATE/'B12';p=e(105)/'A/scratch/b12'
    q=p/'weights.pt'
    require(digest(q)==read(p/'train-result.json')['sha256'],'E105 B12')
    plan=read(X/'early/verified.json')
    reg=pin(root,dict(code='dev only, frozen historical and strict fixed course, no feedback',device=profile(torch),new=plan['semantic'],archive=digest(A/'seal.json')),
      [Path(__file__),X/'early112.py',X/'online112.py',X/'early/verified.json',q,p/'train-result.json',checked_index()['B12']])
    def measure(st,who):
        l=initialize(st,95002,.0001)
        out=action_dev(l.net,root/who)
        require(out['weights']==initial_weights(st),'weights')
        return read(root/who/'dev.json')
    old=measure(archival('B12'),'archived')
    fixed=measure(torch.load(q,map_location='cpu',weights_only=True)['state'],'fixed')
    pair=[read(X/'early'/arm/'B12/dev.json')for arm in ('A','B')]
    require(pair[0]==pair[1] and digest(X/'early/A/B12/dev.json')==plan['dev']['tape'],'A B')
    rs={'archived':old,'fixed':fixed,'own':pair[0]}
    scores={k:behavior(z)for k,z in rs.items()}
    paired={k:metrics.compare(z,pair[0]) for k,z in rs.items() if k!='own'}
    require(scores['fixed']['wins']==6 and scores['archived']['wins']==23,'historical')
    save(root/'verified.json',dict(registration=reg,scores=scores,paired=paired))
    for k in scores:print(k,scores[k],flush=True)
def summary(groups):
    rides=[r for g in groups for r in g['rides']]
    require(len(rides)==4*len(groups) and all(t['varying']==(len({x['actual_return'] for x in t['rides']})>1)for t in groups),'labels')
    return dict(groups=len(groups),variants=sum(t['varying'] for t in groups),mixed=sum(t['wins'] in (1,2,3)for t in groups),
                tasks=len(set(t['task']for t in groups)),kinds=Counter(t['kind']for t in groups),updates=groups[-1]['updates'],
                **behavior(rides))
def assess_d25(n):
    setup()
    root=LOCATE/('D25-'+str(n))
    path=F/'runs'/D25
    a,b=[verified_end(HEAD,s,D25,n)for s in ('A','B')]
    m,state,tape,info=a
    require(receipt(m)==receipt(b[0]) and fingerprint(state)==fingerprint(b[1]) and b[2]==tape and info==b[3],'paired')
    spec=read(HEAD/'A'/tag(D25,n)/'contract.json')
    r=pin(root,dict(arm='archive vs exact paired stream',token=receipt(m),source=spec),[Path(__file__),Path(metrics.__file__),
        X/'matchedpair112.py',X/'outlets112.py',HEAD/'registration.json',path/'groups.jsonl',path/str(n)/'weights.pt'])
    left=list(historical_tape(D25,n));right=list(map(json.loads,tape.splitlines()))
    x,y=summary(left),summary(right)
    require(min(x['steps'],y['steps'])>=n and y['steps']==m['end']['commands'],'budget')
    values={}
    if n==131072:
        old=read(path/str(n)/'dev/rides.json')
        pair=[read(HEAD/s/tag(D25,n)/'dev.json')for s in ('A','B')]
        require(pair[0]==pair[1],'dev mismatch')
        values=dict(archive=behavior(old),own=behavior(pair[0]),paired=metrics.compare(old,pair[0]))
    out=dict(registration=r,archive=x,own=y,dev=values,delta=diff_pair(left,right),
        confirmed=receipt(m),first_update=info['probe'],queue=sorted(state['queue']),end=m['end'])
    save(root/'verified.json',out)
    print(n,x,y,out['delta']['first'].get('action'),flush=True)
    if values:print('dev',values['own'])
if __name__=='__main__':
    if sys.argv[1]=='B12':score_root()
    else:assess_d25(int(sys.argv[1]))
