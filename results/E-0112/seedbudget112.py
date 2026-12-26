"""M-04/M-19. Resolve the 1024-command stopping rule and count actual GRPO work for every frozen local seed."""
from scope112 import *
import cutlist112
import collections,math,zlib
ENTRY=Path(__file__);BASE=X/'checks/dispersion-cost'/digest(ENTRY)[:10]
ROOT=X/'checks/dispersion'/digest(X/'spread112.py')[:10]/'local'
def analyze(arm,seed,reg,cfg,publication):
    folder=ROOT/arm/str(seed);path=folder/'independent/M1-1024'
    require(digest(folder/'frozen.json')==publication['proof'][arm+'/'+str(seed)],'frozen')
    snapshot=read(folder/'frozen.json');c=read(path/'contract.json');gen,=path.glob('gen-*')
    m=read(gen/'receipt.json')
    require(digest(gen/'receipt.json')==(gen/'COMMIT').read_text('ascii') and m['identity']==c and snapshot['master']==reg and
        snapshot['registration']==c['registration']==digest(folder/'registration.json') and
        snapshot['proof']==read(folder/'receipt.json') and m['semantic']==snapshot['proof']['key'],'contract')
    for f,k in [('extra.json','extra'),('tape.bin','tape'),('state.pt','state')]:
        require(digest(gen/f)==m[k],'corrupt '+f)
    require(c['budget']==c['config']['budget']==1024 and c['width']==4 and c['config']['seed']==c['seed']==seed and
       c['config']['initial']==cfg['actor'][arm]['weights'] and c['options']['parameter_mask']==[623],'controls')
    rows=[json.loads(line)for line in zlib.decompress((gen/'tape.bin').read_bytes()).splitlines()]
    stats=snapshot['steps']['1024']['steps'];data=collections.Counter()
    lengths=[];signal=0;worst=(0,'','');calls=0
    for j,g in enumerate(rows,1):
        ride=g['rides']
        require(g['accepted'] and len(ride)==len(g['adv'])==4 and g['group']==j and len({t['name']for t in ride})==1,'group')
        require(data['commands']<1024 and all(t['steps']==len(t['commands'])for t in ride),'first crossing')
        worst=max(worst,max((t['steps'],t['name'],t['status'])for t in ride))
        lengths.append(sum(t['steps']for t in ride))
        calls+=1
        apply=calls*2 if calls==16 or j==len(rows) else 0
        if apply>0:calls=0
        require(len(g['norms'])==g['applied']==apply and all(math.isfinite(x)and x>=0 for x in g['norms']),'batch')
        data.update(groups=1,updates=apply,commands=lengths[-1],varying=int(g['varying']),
                nonzero_updates=sum(x!=0 for x in g['norms']),nonzero_advantages=sum(x!=0 for x in g['adv']),
                retries=int(g['kind']=='retry'),wins=sum(t['success']for t in ride),truncated=sum(t['status']=='LIMIT'for t in ride))
        require(g['pending']==4*calls and data['commands']==g['commands']and data['updates']==g['updates'],'position')
    require(data['commands']>=1024 and not calls and
        all(data[k]==stats[k]for k in ('commands','groups','updates','wins','varying','nonzero_advantages','nonzero_updates')) and
        all(data[k]==snapshot['end'][k]==m['end'][k] for k in ('commands','groups','updates')),'actual work')
    return dict(data,release=digest(gen/'receipt.json'),lengths=lengths,longest=worst,
                before=data['commands']-lengths[-1],overshoot=data['commands']-1024,
                case_pairs=[[g['task'],g['kind']] for g in rows],final=m['weights'])
def inspect():
    reg=digest(ROOT/'registration.json');cfg=read(ROOT/'registration.json')['spec'];index=read(ROOT/'frozen.json')
    require(index['master']==reg and cfg['seeds']==list(range(96001,96021)),'assignment')
    arms=('archive','rebuilt');roll={};notify={};links={}
    for arm in arms:
        roll[arm]={str(n):analyze(arm,n,reg,cfg,index) for n in [95002,*cfg['seeds']]}
        items=[roll[arm][str(n)] for n in cfg['seeds']]
        notify[arm]={k:dict(total=sum(q[k] for q in items),low=min(q[k]for q in items),high=max(q[k]for q in items))
           for k in ('commands','groups','updates','nonzero_updates','nonzero_advantages','retries','overshoot','wins','varying','truncated')}
        notify[arm].update(weights=len(set(x['final']for x in items)),max_case=max((x['commands'],s)for s,x in roll[arm].items()if s!='95002'))
    for n in cfg['seeds']:
        a,b=[roll[t][str(n)] for t in arms];first=next((k+1 for k,(x,y)in enumerate(zip(a['case_pairs'],b['case_pairs']))if x!=y),None)
        links[str(n)]=dict(first_different=first,common=min(a['groups'],b['groups']) if first is None else first-1,
                      shared_order=a['case_pairs']==b['case_pairs'],equal_work=a['updates']==b['updates'])
    result=dict(entry=digest(ENTRY),preregistration=reg,frozen=digest(ROOT/'frozen.json'),cohorts=notify,subjects=roll,pairs=links,
        scope='No additional rides. Seed 95002 kept as a separate reference outside the two sets of 20.')
    print(name(BASE),save(BASE/'verified.json',result),{k:(v['commands'],v['groups'],v['nonzero_updates'],v['max_case'])for k,v in notify.items()})
    print('equal work',sum(v['equal_work'] for v in links.values()),'equal tasks',sum(v['shared_order']for v in links.values()))
if __name__=='__main__':inspect()
