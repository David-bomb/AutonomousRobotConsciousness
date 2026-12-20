"""Independent orientation acquisition. Workers read training-only banks, never historic trajectories of failed attempts."""
from outlets112 import *
EXPAND=X/'expansion'
REPEAT=X/'reexplore'
OREF=F/'orientation-exploration'
LREF=F/'leader-reexploration'
ACQ_CODE=F_CODE+[Path(__file__),*[F/(n+'.py') for n in ('orientation_expansion','expanded_elite_data','leader_reexplore')]]
def prior_discovery(second,hist):
    if not second:return {}
    if hist:return read(OREF/'expansion-result.json')['new_native_wins']
    return {}
def acquire_root(second,hist):
    return (X/'checks/rotations'/digest(Path(__file__))[:10]/('later' if second else 'initial')) if hist else REPEAT if second else EXPAND
def acq_teachers(second):
    return dict(old25=PARENT25,online28=transfer_input('W1')) if second else dict(old25=PARENT25)
def signature(second,hist):
    info=acq_teachers(second)
    files=[*ACQ_CODE,A/'seal.json']
    if hist:
        files+=[OLD/'selected.z',CASES,OLD/'verified.json',X/'dependencies.json',OREF/'registration.json',OREF/'expansion-result.json',
                F/'expanded-elite/banks.json',LREF/'registration.json',LREF/'complete.json']
        actors={k:digest(checked_index()['D25' if k=='old25' else 'R28']) for k in info}
        layout=digest(CASES);native=digest(OLD/'selected.z')
        earlier=digest(OREF/'expansion-result.json') if second else ''
    else:
        actors={k:pair_input(v) for k,v in info.items()}
        layout=read(LAYOUT/'verified.json')['raw'];native=read(PACKED/'verified.json')['detail']['data']
        earlier=read(EXPAND/'verified.json')['raw'] if second else ''
    plan=dict(historical=hist,second=second,teachers=actors,maps=layout,native=native,previous=earlier,torch=torch.__version__,threads=1,
              selection='min steps, commands, arm, successful-entry index. Preserve pilot split, use inverse orientation on every win.',
              seeds='E103-reexplore/{tid}/{ori}/{j}' if second else 'E103-orient/{tid}/{i}',pilot='eight unsolved per family; require 5 union and 2 new only' if second else
              'eight unsolved per family; require 4 oriented only and strictly more distinct wins',gate='stop on failed gate. A different protocol must be registered before collecting further.')
    return pin(acquire_root(second,hist),plan,files)
def load_acq(second,arm):
    hist=arm=='hist'
    root=acquire_root(second,hist)
    reg=read(root/'registration.json')
    for f,h in reg['source'].items():require(digest(D/f)==h,f)
    cfg=reg['spec'];require(cfg['historical']==hist and cfg['second']==second and cfg['torch']==torch.__version__,'configuration')
    specs=acq_teachers(second)
    if hist:
        inputs=[D/f for f in reg['source']]+[checked_index()[k] for k in ('D25','R28')]
    else:
        inputs=[*layout_files(arm),*decision_files(arm),*[p for info in specs.values() for p in packed_parent(info,arm)],
                *peer_inputs(root,['pilot','complete'])]
        if second:inputs+=layout_files(arm,EXPAND)
    opened=own_input(root,arm,inputs)
    if hist:
        tasks=native_input(read(CASES)['native']);current=unpack_controls(OLD)['native'];previous=prior_discovery(second,hist)
        nets={k:mknet(archival('D25' if k=='old25' else 'R28')) for k in specs}
    else:
        maps,report=bundle(LAYOUT,arm)
        require(cfg['maps']==report['raw'] and cfg['native']==digest(PACKED/arm/'selected.z'),'base')
        tasks=native_input(maps['family']['native']);current=small_bank(arm)['native'];previous={};nets={}
        if second:
            first,pr=bundle(EXPAND,arm);require(cfg['previous']==pr['raw'],'previous')
            previous=first['wins']
        for k,info in specs.items():
            m,st,_,_=source_receipt(info,arm)
            require(receipt(m)==cfg['teachers'][k],'parent')
            nets[k]=mknet(st['net'])
    require(set(previous).isdisjoint(current),'previously unseen')
    return root,tasks,set(current)|set(previous),nets,opened
def populations(tasks,solved,second):
    by=defaultdict(list)
    for t in sorted(set(tasks)-solved):by[tasks[t]['family']].append(t)
    pilot=[]
    for fam,rows in sorted(by.items()):
        n=min(8,len(rows)) if second else 8
        require(len(rows)>=n,'family size')
        s='E103-leader-reexplore/' if second else 'E103-orientation-explore/'
        pilot+=random.Random(s+fam).sample(rows,n)
    require(second or len(pilot)==80,'80 train pilot')
    return pilot,sorted(set(tasks)-solved-set(pilot))
def oriented(env,net,row,second,base=None):
    tid=row['task_id']
    results=[];certified=[]
    for k in range(8):
        mirror,turns=divmod(k,4)
        if not second and not k:data=base[:4]
        else:
            variant=env.transformed(row,turns,bool(mirror))
            require(shape(variant['grid'])==row['geometry'],'changed geometry')
            seeds=[f'E103-reexplore/{tid}/{k}/{j}' if second else f'E103-orient/{tid}/{4*k+j}' for j in range(4)]
            data=env.collect(net,variant,seeds)
        mapping=env.action_map(turns,bool(mirror))
        for j,r in enumerate(data):
            if not r['success']:continue
            travel=course.CourseRide(row)
            for i,cmd in enumerate(r['commands'],1):
                require(travel.step(mapping.index(int(cmd)))[1]==(i==r['steps']),'physical end')
            native=travel.record()
            require(all(native[t]==r[t] for t in ('status','actual_return','shortest','steps','bumps','refuels','repairs')),'inverse')
            certified.append(dict(orientation=k,trial=j,native=native))
        results.extend(data)
    require(len(results)==32 and sum(r['success'] for r in results)==len(certified),'rides')
    return dict(rides=results,certified=certified)
def acquisition(env,nets,row,second):
    tid=row['task_id']
    if second:return {k:oriented(env,net,row,True) for k,net in nets.items()}
    net=nets['old25']
    control=env.collect(net,row,[f'E103-orient/{tid}/{i}' for i in range(32)])
    return dict(control=dict(rides=control),oriented=oriented(env,net,row,False,control))
def optimum(data):
    options=[]
    for name_,group in data.items():
        rides=group['rides'] if name_=='control' else [v['native'] for v in group['certified']]
        for j,r in enumerate(rides):
            if r['success']:options.append((r['steps'],r['commands'],name_,j,r))
    if not options:return None
    return min(options,key=lambda x:x[:4])
def order_sources(wins):
    families=defaultdict(list)
    for tid,v in wins.items():families[v['family']].append(tid)
    decks={fam:random.Random('E103-expanded/'+fam).sample(sorted(v),len(v)) for fam,v in sorted(families.items())}
    order=[]
    while any(decks.values()):
        for deck in decks.values():
            if deck:order.append(deck.pop())
    return order
def check_winners(wins,second,split,stage):
    old=read(LREF/'complete.json')['additional_native'] if second else read(OREF/'expansion-result.json')['new_native_wins']
    expected={t:v for t,v in old.items() if t in split}
    require(expected.keys()==wins.keys(),'selected ids '+stage)
    for t,v in wins.items():
        require({k:r for k,r in v.items() if k!='source'}=={k:r for k,r in expected[t].items() if k!='source'},'chosen path '+t)
def do_acquire(second,arm):
    cpu_only()
    hist=arm=='hist';env=pair_env()
    root,tasks,solved,nets,opened=load_acq(second,arm)
    folder=root/arm;reg=digest(root/'registration.json')
    pilot,remain=populations(tasks,solved,second)
    if hist:
        ref=read((LREF if second else OREF)/'registration.json')
        require(pilot==ref['pilot' if second else 'ids'],'pilot')
        if second:require(remain==ref['remaining'],'remaining')
    table={};receipts={};stats={}
    for phase,ids in [('pilot',pilot),('remaining' if second else 'confirmation',remain)]:
        counts=Counter();new={}
        for i,tid in enumerate(ids,1):
            p=folder/'traces'/(tid+'.z');index=p.with_suffix('.json')
            if index.exists():
                meta=read(index)
                require(meta['reg']==reg and meta['id']==tid and meta['hash']==digest(p),'resume')
                data=json.loads(zlib.decompress(p.read_bytes()))
            else:
                data=acquisition(env,nets,tasks[tid],second)
                sha256=save(p,zlib.compress(pack(data),4))
                save(index,dict(reg=reg,id=tid,hash=sha256))
            receipts[tid]=digest(index)
            m={k:sum(r['success'] for r in v['rides']) for k,v in data.items()}
            for k,v in data.items():
                counts[k+'_wins']+=m[k];counts[k+'_commands']+=sum(r['steps'] for r in v['rides'])
                counts[k+'_solved']+=int(m[k]>0)
            a,b=('old25','online28') if second else ('control','oriented')
            counts.update(maps=1,union=int(m[a]+m[b]>0),first_only=int(m[a]>0==m[b]),second_only=int(m[b]>0==m[a]),both=int(m[a]>0 and m[b]>0))
            if not second:counts['shared_commands']+=sum(r['steps'] for r in data['control']['rides'][:4])
            pick=optimum(data)
            if pick:
                _,_,source,trial,r=pick
                require(r['name']==tasks[tid]['name'] and r['shortest']==tasks[tid]['feasible_length'],'original')
                new[tid]=dict(family=tasks[tid]['family'],phase=phase,source=receipts[tid],arm=source,native=r,
                              **{('trial' if second else 'entry'):trial})
            if i%10==0:print(utc(),arm,phase,i,'/',len(ids),'wins',len(new),flush=True)
        if hist:check_winners(new,second,ids,phase)
        table.update(new);stats[phase]=counts
        if phase=='pilot':
            gate=(counts['union']>=5 and counts['second_only']>=2) if second else (
                counts['second_only']>=4 and counts['oriented_solved']>counts['control_solved'])
            proof=dict(registration=reg,gate=gate,pilot=pilot,stats=counts,traces=sha(pack(receipts)),wins=sha(pack(new)))
            save(folder/'pilot.json',proof)
            if not hist:wait_peer(root,arm,'pilot',proof)
            require(gate,'acquisition gate failed')
    order=sorted(table) if second else order_sources(table)
    if hist and not second:require(order==read(F/'expanded-elite/banks.json')['added'],'family order')
    result=dict(wins=table,order=order,initial=len(solved),traces=receipts,stats=stats)
    report=dict(count=len(table),before=len(solved),after=len(solved)+len(table),rows=len(receipts),stats=stats,
                families=len({v['family'] for v in table.values()}),sha=sha(pack(table)))
    save(folder/'read-set.json',sorted(opened))
    if hist:
        save(root/'verified.json',dict(registration=reg,detail=report,raw=save(root/'data.z',zlib.compress(encode_material(result),4))))
        print(name(root),report,flush=True)
    else:close(root,arm,reg,result,report)
if __name__=='__main__':
    k,mode=sys.argv[1:3]
    for phase in k.split(','):
        require(phase in ('initial','later'),'phase')
        second=phase=='later'
        if mode=='control':
            signature(second,True);do_acquire(second,'hist')
        elif mode=='run':
            signature(second,False);run_pair(Path(__file__),acquire_root(second,False),[phase])
        else:do_acquire(second,mode)
