"""M-04. Optional independent-seed experiments after both main subjects are frozen.
Two estimands, never pooled. A fixed E50 and a fresh curriculum have different endpoints.
No historic teacher, no feedback from later scores. Audit-only paths.
"""
from scope112 import *
import early112 as early,latewire112 as wire,freeze112 as terminal,roads112 as roads
import online112 as online,stream112 as streams,devproof112 as dev
from unittest.mock import patch
import collections,statistics,subprocess
HERE=Path(__file__)
ROOT=X/'checks/dispersion'/digest(HERE)[:10]
torch=early.torch
TYPES=('local','roots')
def ready():
    gate=terminal.VER/'verified.json'
    proof=read(gate)
    require(proof['terminal']==digest(terminal.WAY/'terminal.json') and
            proof['paired']==digest(terminal.CERT/'paired.json') and
            read(terminal.CERT/'verified.json')['registration']==digest(terminal.CERT/'registration.json'),'complete VH-01 first')
    return digest(gate)
def data(key):
    require(key in TYPES,'unknown mode')
    return ROOT/key
def parent(which):
    if which=='archive':return wire.history_parent('E50')
    require(which=='rebuilt','local actor')
    return terminal.source_receipt(terminal.pathspec('E50'),'A')
def register(key,seeds):
    vh=ready()
    require(len(set(seeds))==len(seeds)>=2 and 95002 not in seeds and all(0<u<2**31 for u in seeds),'seed set')
    folder=data(key)
    spec=dict(vh=vh,study=key,seeds=seeds,archive=digest(A/'seal.json'),device=early.profile(torch),
        panel=digest(dev.DEV),maps=read(wire.LAYOUT/'verified.json')['raw'],
        rule='fixed endpoint, retrospective maximum for description only, earliest tie, retain every registered seed, no selection',
        measures=['successes/100','eight detours, by ID','success>=50','mean and sd','matched win/loss and command change'],
        scope='E-0018 dev only. Conditional sensitivity. Neither suffix nor prefix is an end-to-end retraining.')
    files=[HERE,X/'early112.py',X/'latewire112.py',X/'online112.py',X/'devproof112.py',X/'walkproof112.py',
           terminal.VER/'verified.json',wire.LAYOUT/'verified.json',dev.DEV,dev.OLD,*wire.plan_input()]
    if key=='local':
        spec.update(actor={k:parent(k)[0]for k in ('archive','rebuilt')},rule_m1=wire.schedule()['M1'],checkpoints=['E50','M1'],
            endpoint='M1',variation='change one M1 seed for shuffle, schedule and sampling, keep E50, column 623 and 1024-command threshold')
        files.extend([*terminal.CODE,terminal.WAY/'E50/verified.json',online.checked_index()['E50']])
    else:
        spec.update(prototype=digest(early.ROOT/'registration.json'),checkpoints=['B%02d'%j for j in range(1,13)],endpoint='B12',
            variation='fresh network seed for SARSA and B00, own teacher election and adaptive schedule, original stage seeds and quotas',
            gate='Run the 120-parent and 110-pair training check at B12. Stop B12 regardless of gate. No M1 inference.')
        files.extend([early.ROOT/'registration.json',*roads.ROAD_CODE])
    h=early.pin(folder,spec,files)
    print(name(folder),h,key,seeds,flush=True)
def config(key):
    folder=data(key);p=folder/'registration.json';entry=read(p);s=entry['spec']
    require(s['study']==key and s['vh']==ready()and s['archive']==digest(A/'seal.json')and
            s['device']==early.profile(torch)and s['panel']==digest(dev.DEV),'experiment')
    for f,h in entry['source'].items():require(digest(D/f)==h,'changed '+f)
    return folder,digest(p),s
def scan(arena,tape,weights):
    rows=read(tape);winners=[];observed=collections.Counter();classes=collections.Counter()
    require(len(rows)==100 and {r['name']for r in rows}==set(arena),'dev panel')
    for r in rows:
        g=arena[r['name']]
        observed.update(dev.rules.audit(g,r,(g.direct,g.real)))
        if r['success']:winners.append(r['name']);classes[g.skill]+=1
    require(len(winners)==observed['success'],'replay')
    return dict(file=name(tape),tape=digest(tape),weights=weights,wins=len(winners),solved=sorted(winners),
        detours=sorted(n for n in winners if arena[n].skill=='detour'),by_skill=classes,counters=observed)
def freeze_local(folder,plan,reg,which,seed):
    root=folder/which/str(seed);origin=parent(which)
    require(origin[0]==plan['actor'][which],'donor')
    layout,sign=wire.bundle(wire.LAYOUT,'A')
    rule=plan['rule_m1']
    require(sign['raw']==plan['maps']and rule['thresholds']==[1024]and rule['cols']==[623],'experiment')
    recorded={}
    def record(dest,s,k,v):
        require(dest==root and s=='independent'and k=='M1-1024','receipt')
        recorded[k]=v
        save(dest/'receipt.json',v)
    key=early.pin(root,dict(master=reg,parent=origin[0]['semantic'],seed=seed,kind=which),[HERE])
    with patch.object(streams,'wait_peer',record):
        r,stats=wire.prepared_online(root,'independent','M1',key,origin,layout,rule,seed=seed)
    m=r[0];tag=root/'independent/M1-1024'
    require(recorded['M1-1024']==wire.receipt(m) and m['identity']['seed']==seed and m['end']['commands']>=1024,'terminal')
    if seed==95002:
        if which=='archive':
            require(m['weights']==online.initial_weights(online.archival('M1')) and m['end']['commands']==1149,'archive replication')
        else:
            main=terminal.source_receipt(terminal.pathspec('M1'),'A')
            require(m['parts']==main[0]['parts'] and r[2]==main[2],'paired seed reference')
    return save(root/'frozen.json',dict(proof=recorded['M1-1024'],steps=stats,registration=key,master=reg,end=m['end']))
def local_train():
    folder,reg,plan=config('local')
    out={}
    for seed in [95002,*plan['seeds']]:
        for which in plan['actor']:
            early.setup()
            out[which+'/'+str(seed)]=freeze_local(folder,plan,reg,which,seed)
    save(folder/'frozen.json',dict(master=reg,proof=out))
def local_score():
    folder,reg,plan=config('local');all_runs=read(folder/'frozen.json')
    require(all_runs['master']==reg and len(all_runs['proof'])==2*(len(plan['seeds'])+1),'frozen all')
    arena=dev.panel()
    for which in plan['actor']:
        ref=online.checked_index()['E50'].parent/'dev/rides.json'if which=='archive'else terminal.WAY/'E50/A/dev.json'
        if which=='rebuilt':require(read(ref)==terminal.measured(terminal.WAY/'E50','A'),'paired E50')
        base=scan(arena,ref,plan['actor'][which]['weights'])
        for seed in plan['seeds']:
            root=folder/which/str(seed);p=root/'independent/M1-1024'
            require(digest(root/'frozen.json')==all_runs['proof'][which+'/'+str(seed)],'frozen')
            snap=read(root/'frozen.json')
            m,state,_,_=wire.obtain(p,read(p/'contract.json'))
            require(wire.receipt(m)==snap['proof']and m['identity']['registration']==snap['registration']==digest(root/'registration.json'),'load')
            score=early.action_dev(terminal.act.cuda_policy(state['net']),root)
            require(score['weights']==m['weights'] and digest(root/'dev.json')==score['tape'],'assessment')
            result=scan(arena,root/'dev.json',m['weights'])
            finish(root,reg,plan,dict(E50=base,M1=result),dict(frozen=digest(root/'frozen.json'),end=m['end']))
def check_subject(spec,original,seed):
    require(spec['seed']==seed and spec['roots']==[seed,seed],'subject seed')
    expected=[dict(row,model_seed=seed) for row in original['base']]
    require(len(expected)==5 and spec['base']==expected,'model or deck registration')
def new_teacher(seed):
    folder,reg,plan=config('roots');base=folder/str(seed)
    require(seed in plan['seeds']and plan['prototype']==digest(early.ROOT/'registration.json'),'seed and policy')
    original=read(early.ROOT/'registration.json')
    spec=dict(original,seed=seed,master=reg,roots=[seed,seed],base=[dict(row,model_seed=seed) for row in original['base']],
              comparison='independent subject, not a paired replicate',
              limits='B12 only. No reuse. Original quota and rule.',code={**original['code'],name(HERE):digest(HERE)})
    check_subject(spec,original,seed)
    save(base/'registration.json',spec)
    def stamp(dest,s,k,v):
        require(dest==base and s=='A'and k in spec['ordering'],'stamp')
        save(dest/'sync'/s/(k+'.json'),v)
    init=early.setup
    def seed_setup(v=seed):
        require(v==seed,'key')
        init(v)
        require(early.learning.SEED==seed,'actual learner seed')
    # The original loop calls setup() before SARSA and setup(seed) before B00.
    with patch.multiple(early,ROOT=base,wait_peer=stamp,setup=seed_setup):
        require(early.run('A',False)==0,'root')
def roots_gate(folder,report,seed):
    root=folder/str(seed);origin=root/'A'
    check_subject(read(root/'registration.json'),read(early.ROOT/'registration.json'),seed)
    signed=read(origin/'done.json')
    require(digest(root/'registration.json')==signed['registration']and read(root/'registration.json')['seed']==seed,'origin')
    file=origin/'B12';parent=read(file/'contract.json')
    meta,state,_,_=early.load(file,parent)
    require(meta['semantic']==signed['semantic'] and parent['registration']==signed['registration']and
           wire.receipt(meta)==read(root/'sync/A/B12.json'),'exact parent')
    layout,sig=roads.bundle(roads.LAYOUT,'A')
    require(sig['raw']==report['maps'],'same maps')
    family=layout['family']
    c=roads.parents(family)
    t=roads.mknet(state['net'])
    levels=roads.newlevels(t.cuda(),c['selected'],roads.rows_of(family))
    add=roads.endpairs(family,c['selected'])
    verdict,paths=roads.endpoint_gate(t,add,roads.native_input(family['native']),levels['tape'])
    require(verdict['n']==110 and c['width']==12,'same pilot size')
    save(root/'training-pilot.json',dict(parent=meta['weights'],result=verdict,tapes=paths,levels=levels))
    return dict(parent=meta['weights'],gate=verdict,control=digest(root/'training-pilot.json'))
def roots_score():
    folder,reg,plan=config('roots')
    frozen={str(seed):digest(folder/str(seed)/'A/done.json')for seed in plan['seeds']}
    save(folder/'frozen.json',dict(master=reg,proof=frozen))
    arena=dev.panel();teacher=set();actors=set()
    for seed in plan['seeds']:
        root=folder/str(seed);boundary=roots_gate(folder,plan,seed)
        s1=read(root/'A/S1/contract.json')['initial'];init=read(root/'A/B00.json')
        require(s1 not in teacher and init['weights']not in actors and init['weights']!=read(early.ROOT/'A/B00.json')['weights'],'fresh start')
        teacher.add(s1);actors.add(init['weights']);graded={}
        chain=digest(root/'A/B00.json')
        for tag in plan['checkpoints']:
            dest=root/'A'/tag;t=read(dest/'contract.json')
            m,state,_,_=early.load(dest,t)
            require(t['parent']==chain and t['registration']==digest(root/'registration.json')and
                    wire.receipt(m)==read(root/'sync/A'/(tag+'.json')),'course')
            chain=m['semantic']
            score=read(dest/'score.json')if tag=='B12'else early.action_dev(terminal.act.cuda_policy(state['net']),dest)
            require(m['weights']==score['weights'] and digest(dest/'dev.json')==score['tape'],'assessment')
            graded[tag]=scan(arena,dest/'dev.json',m['weights'])
        finish(root,reg,plan,graded,dict(frozen=frozen[str(seed)],S1=s1,B00=init,chosen=read(root/'A/teacher.json')['chosen'],pilot=boundary))
def finish(root,reg,plan,scores,info):
    seq=plan['checkpoints'];end=plan['endpoint']
    require(list(scores)==seq and seq[-1]==end,'prespecified set')
    best=max(seq,key=lambda k:scores[k]['wins'])
    comparison=online.compare(read(D/scores[best]['file']),read(D/scores[end]['file']))
    meta=save(root/'paired.json',comparison)
    save(root/'observed.json',dict(master=reg,hash=meta,record=info,scores=scores,best=best,terminal=end,
       optimism=scores[best]['wins']-scores[end]['wins']))
    print(name(root),end,scores[end]['wins'],best,scores[best]['wins'],flush=True)
def distribution(items,names):
    y=[x['wins']for x in items]
    return dict(n=len(items),scores=y,mean=statistics.mean(y),sample_sd=statistics.stdev(y),min=min(y),max=max(y),
        meets=sum(v>=50 for v in y),fraction=sum(v>=50 for v in y)/len(y),
        detours={n:sum(n in x['detours']for x in items) for n in names})
def summary(key):
    folder,reg,plan=config(key);info={}
    detours=sorted(n for n,v in dev.panel().items()if v.skill=='detour')
    require(len(detours)==8,'detour labels')
    for actor in (plan['actor']if key=='local'else ['']):
        out={};final=[];maximum=[]
        for seed in plan['seeds']:
            p=folder/actor/str(seed);src=p/'observed.json';r=read(src)
            require(r['master']==reg and digest(p/'paired.json')==r['hash'],'summary')
            for v in r['scores'].values():require(digest(D/v['file'])==v['tape'],'dev changed')
            f=r['scores'][r['terminal']];best=r['scores'][r['best']]
            final.append(f);maximum.append(best)
            out[str(seed)]=dict(source=digest(src),scores=[r['scores'][j]['wins']for j in plan['checkpoints']],best=r['best'],
                wins=f['wins'],covered=len(f['detours']),optimism=r['optimism'],record=r['record'])
        info[actor or 'fresh']=dict(seeds=out,terminal=distribution(final,detours),best=distribution(maximum,detours),
            mean_gap=statistics.mean(x['optimism']for x in out.values()))
    save(folder/'verified.json',dict(registration=reg,frozen=digest(folder/'frozen.json'),results=info,
        boundary=plan['scope'],statistic='sample sd, tie earliest, no reranking of the main result'))
    print(name(folder),{k:(v['terminal']['scores'],v['best']['scores'],v['mean_gap'])for k,v in info.items()})
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='subjects':
        seeds=read(data('roots')/'registration.json')['spec']['seeds']
        require(len(seeds)==2,'one pair of independent seeds per pass')
        jobs=[]
        for seed in seeds:
            log=data('roots')/(str(seed)+'-'+utc().replace(':','-')[:19]+'.log')
            with log.open('xb')as f:jobs.append(subprocess.Popen([sys.executable,'-B','-u','-X','utf8',__file__,'new',str(seed)],stdout=f,stderr=subprocess.STDOUT))
        failures=[q.wait() for q in jobs]
        require(not any(failures),str(failures))
    else:
        early.setup()
        if mode=='register':register(sys.argv[2],list(map(int,sys.argv[3:])))
        elif mode=='local':local_train();local_score();summary('local')
        elif mode=='new':new_teacher(int(sys.argv[2]))
        elif mode=='roots':roots_score();summary('roots')
        else:raise ValueError(mode)
