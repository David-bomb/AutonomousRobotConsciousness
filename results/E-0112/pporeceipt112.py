"""Independent PPO handoff proof. A and B register separate networks, observations and training records."""
from proofsources112 import *
PUB=X/'checks/ppo-donor'/digest(Path(__file__))[:10]
PPO=X/'ppo'
def verify(partial=False):
    p=read(PPO/'registration.json');proof=read(X/'checks/ppo-pools.json')
    require(digest(X/'checks/ppo-pools.json')==p['inputs'][name(X/'checks/ppo-pools.json')],'plan seal')
    require(p['seed']==95002 and p['method']=='ppo','PPO')
    donor=tandem(X/'early','Lambda6')[0]
    require(donor['key']==p['parent'],'teacher')
    fresh=read(X/'early/sync/A/B00.json')
    for s in 'AB':
        one=read(X/'early'/s/'B01/contract.json')
        require(fresh==read(X/'early/sync'/s/'B00.json') and fresh==read(X/'early'/s/'B00.json'),'B00')
        require(one['parent']==sha(pack(fresh)) and one['initial']==fresh['fresh'] and
                fresh['teacher']==read(X/'early/sync'/s/'adapt7.json')['key'],'random initialization')
    prev=None;seen={};choice=None;networks=set()
    for label in p['tags']:
        if partial and not all((PPO/'sync'/a/(label+'.json')).is_file()for a in 'AB'):break
        if label=='elect':
            a,b=[read(PPO/'sync'/s/'elect.json')for s in 'AB']
            require(a==b,'elect')
            scores=a['scores']
            for side in ('normal','low'):
                require(seen[side+'5']['receipt']['weights']==scores[side]['weights'],'elect weights')
                for s in 'AB':
                    dev=PPO/s/(side+'5')/'dev.json';summary=scores[side];data=read(dev)
                    require(digest(dev)==summary['tape'] and len(data)==100 and sum(r['success']for r in data)==summary['wins'],'fixed score')
                    require(sum(r['steps']for r in data)==summary['steps'] and sum(r['bumps']for r in data)==summary['bumps'],'tie')
            picked=min(('normal','low'),key=lambda k:(-scores[k]['wins'],scores[k]['bumps']/scores[k]['steps']))
            require(picked==a['chosen'],'donor')
            choice=a;prev=seen[picked+'5']
            continue
        receipt,meta,raw,d=tandem(PPO,label);ident=meta['identity']
        trials=[json.loads(line)for line in raw.splitlines()]
        require(ident['kind']=='ppo' and ident['width']==1 and ident['budget']==8192 and ident['reward']=='log-linear-exp','role')
        key='ppo-families'+label[-1] if label.startswith('fam') else 'ppo-mixed-'+label
        require(ident['data']==proof[key] and set(ident['current'])<={r['name']for r in trials},'deck '+label)
        if label in ('low1','normal1'):
            require(ident['parent']==p['parent'] and ident['start']['commands']==ident['start']['updates']==0,'reset')
        else:require(ident['parent']==prev['receipt']['key'] and ident['start']==prev['end'],'continuation')
        steps=sum(r['steps']for r in trials)
        require(steps>=8192 and meta['end']['commands']-ident['start']['commands']==steps,'commands')
        proof_=read(d/'extra.json')
        require(proof_['episodes']==len(trials) and proof_['wins']==sum(r['success']for r in trials)and proof_['commands']==steps,'summary')
        prev=seen[label]=dict(receipt=receipt,end=meta['end'],commands=steps,maps=len(ident['current']),seed=ident['seed'],proof=proof_)
        networks.add(receipt['weights'])
    require(fresh['weights']not in networks and fresh['weights']!=donor['weights'],'PPO reused')
    summary=dict(completed=len(seen),election=choice,total_commands=sum(t['commands']for t in seen.values()),
                 total_updates=sum(t['proof']['updates']for t in seen.values()),B00=fresh,lambda6=donor)
    if not partial:
        end=read(PPO/'verified.json')
        require(end['semantic']==prev['receipt']['key'] and end['dev']['weights']==prev['receipt']['weights'] and len(seen)==14,'PPO fam4')
        for s in 'AB':
            require(digest(PPO/s/'fam4/dev.json')==end['dev']['tape'],'assessment')
        summary['final']=end['dev']
        save(PUB/'verified.json',dict(validator=digest(Path(__file__)),reg=digest(PPO/'registration.json'),seen=seen,summary=summary))
    print(name(PUB),len(seen),summary['total_commands'],summary['total_updates'],choice and choice['chosen'],summary.get('final'))
if __name__=='__main__':verify('partial' in sys.argv)
