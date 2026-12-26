"""H-11. Verify the admission decisions from the physical trajectories of the two paired runs."""
from scope112 import *
from collections import Counter,defaultdict
import random,zlib
import walkproof112 as motion
HERE=Path(__file__);OUT=X/'checks/reversals-physical'/digest(HERE)[:10]
TEACH=X/'teachers/first'
REV=X/'reversal'
def same(root,leaf,h=None):
    p=root/'A'/leaf;sig=digest(p)
    require(sig==digest(root/'B'/leaf)and (h is None or h==sig),name(p))
    return read(p)
def choice(old,c,g,d,h,stats):
    a=c['step'];next_=c['ride'];s=old['commands'];q=next_['commands']
    require(a>=1 and s[:a]==q[:a] and int(s[a])==c['straight'] and
           int(q[a])==c['reverse']==(2,3,0,1,6,7,4,5)[int(s[a])],'inverted action')
    label='tie'if old['success']==next_['success']else 'straight' if old['success']else 'reverse'
    require(c['label']==label,'label')
    stats.update(motion.audit(g,next_,(d,h)))
    return next_
def check(mode):
    require(mode in ('pilot','all'),'mode')
    board=read(TEACH/'verified.json');report=same(TEACH,'result.json',board['result'])
    require(digest(TEACH/'registration.json')==board['registration'],'teacher')
    tt=read(REV/'registration.json');require(tt['spec']['teacher']==board['result'],'binding')
    first=same(REV,'first.json');pilot=same(REV,'pilot.json')
    if mode=='all':
        certificate=read(REV/'verified.json');require(certificate['registration']==digest(REV/'registration.json'),'publication')
        a,b=[(REV/s/'data.z').read_bytes()for s in 'AB']
        require(a==b and sha(a)==certificate['encoded'] and sha(zlib.decompress(a))==certificate['raw'],'bundle')
        final=json.loads(zlib.decompress(a))
        require(digest(REV/'A'/'first.json')==final['first'] and digest(REV/'A'/'pilot.json')==final['pilot'],'prior proofs')
    table={r['task_id']:r for r in motion.curriculum()['family']['native']}
    by=defaultdict(list)
    for t,r in table.items():by[r['family']].append(t)
    ids=sorted(t for f,g in sorted(by.items())for t in random.Random('E103-six-more-native/'+f).sample(sorted(g),12))
    require(ids==pilot['ids'] and len(ids)==120 and len(by)==10,'quota')
    names=ids if mode=='pilot'else sorted(table)
    families=defaultdict(Counter);counts=Counter();mini=Counter();early=Counter();stages=Counter()
    winners={};eight={};proofs={};samples=Counter();skills=defaultdict(Counter);extra_families=set()
    for t in names:
        r=table[t];env=motion.Arena(r);d=env.distance();h=env.least(d);skill='optional'if d<=min(env.fuel,env.health*2)else'on_path'if d==h else'detour'
        base=same(TEACH,'tasks/'+t+'.json',report['files'][t])['base']['new']['greedy']
        motion.audit(env,base,(d,h))
        evidence=first['proof'][t];cases=same(REV,'initial/'+t+'.json',evidence[0])
        missing=same(REV,'six/'+t+'.json',final['calls'][t]if mode=='all'else None)
        require(len(cases)==len(missing) and [m['step']for m in cases]==sorted({m['step']for m in cases}),'roots')
        pool=[];supp=[];lens=Counter();log=Counter(maps=1,roots=len(cases),greedy_maps=base['success'])
        if base['success']:supp.append(base)
        for fork,target in zip(cases,missing,strict=True):
            hit=choice(base,fork,env,d,h,samples);lens[fork['label']]+=1
            if hit['success']:pool.append(('first',hit));supp.append(hit)
            k=fork['step'];actions=set(range(8))-{fork['straight'],fork['reverse']}
            require(set(map(int,target))==actions and len(target)==6,'actions')
            hits=0
            for m,ride in target.items():
                require(ride['commands'].startswith(base['commands'][:k]+m),'intervention')
                samples.update(motion.audit(env,ride,(d,h)))
                if ride['success']:supp.append(ride);hits+=1
            n=base['success']+hit['success']+hits
            log.update(new_trials=6,new_commands=sum(r0['steps']for r0 in target.values()),wins_new_actions=hits,
                       new_signal_roots=bool(hits and not base['success']and not hit['success']),mixed_roots=0<n<8,
                       all_fail=n==0,all_finish=n==8,multiple_winners=n>1,only_one_winner=n==1)
        if base['success']:pool.append(('greedy',base))
        log.update(reverse_coverage=int(bool(pool)),all_eight_coverage=int(bool(supp)),added_maps=int(bool(supp and not pool)))
        if supp:eight[t]=min(supp,key=lambda a:(a['steps'],a['commands']))
        require(len(evidence)==(1 if pool else 2),'conditional second pool')
        early.update(maps=1,selected=len(cases),baseline_wins=base['success'],reverse_maps=lens['reverse']>0,straight_maps=lens['straight']>0,
                     alternative_steps=sum(x['ride']['steps']for x in cases),**lens)
        if lens['reverse']:extra_families.add(r['family'])
        if not pool:
            more=same(REV,'second/'+t+'.json',evidence[1])
            require(more['task']==t,'second id')
            for phase in ('single','double'):
                for fork in more[phase]:
                    prior=base
                    if phase=='double':
                        previous=cases[fork['first_index']]
                        require(previous['step']==fork['first_step']<fork['step'],'second position')
                        prior=previous['ride']
                    outcome=choice(prior,fork,env,d,h,samples)
                    if outcome['success']:pool.append((phase,outcome))
                    stages.update({phase:1,phase+'_commands':outcome['steps']})
        if pool:
            key,ride=min(pool,key=lambda x:(x[1]['steps'],x[1]['commands']))
            winners[t]=dict(source=key,record=ride)
        skills[skill].update(log);counts.update(log)
        if t in ids:mini.update(log);families[r['family']].update(log)
        proofs[t]=dict(roots=evidence,six=digest(REV/'A/six'/(t+'.json')))
    mf=sum(v['added_maps']>0 for v in families.values());rf=sum(v['new_signal_roots']>0 for v in families.values())
    gate=(mini['added_maps']>=6 and mf>=3)or(mini['new_signal_roots']>=25 and rf>=3)
    require(mini==pilot['stats']and (mf,rf,gate)==(pilot['mf'],pilot['rf'],pilot['eligible']),'pilot gate')
    if mode=='all':
        require(gate and early==first['totals'] and first['gate'] and early['reverse_maps']>=30 and
                early['straight_maps']>=30 and len(extra_families)>=5,'global criteria')
        require(stages==certificate['detail']['trials']and counts==certificate['detail']['more'],'census')
        require(winners==final['banks']['second-observed-reversal/result.json'] and eight==final['banks']['observed-eight-actions/result.json'],'choice')
    stats=dict(script=digest(HERE),source=digest(REV/'registration.json'),teacher=board['result'],first=early,second=stages,
               pilot=mini,extra=counts,distribution=skills,physical=samples,branches=[len(winners),len(eight)],
               support=[mf,rf],cases=save(OUT/mode/'proofs.json',proofs),same_wins=len(set(winners)&set(eight)))
    save(OUT/mode/'verified.json',stats)
    print(name(OUT),mode,dict(counts),stats['branches'],stats['same_wins'],dict(samples),flush=True)
if __name__=='__main__':check(sys.argv[1])
