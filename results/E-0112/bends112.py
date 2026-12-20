"""H-04. Recreate L38, D43, W44 from their exact inputs, including every successful trajectory."""
from extend112 import *
from maze.grid import destination
from policy_impl import MOVES
BENDS=X/'corners'
DIAG=F/'service-diagonal'
IT=F/'iterated-native'
POS=F/'window-service/positive/result.json'
BEND_CODE=XCODE+[Path(__file__),*[F/(k+'.py') for k in ('service_diagonal_data','service_window_profile','service_leaf_training','iterated_native','iterated_native_data','service_window_training')]]
def bend_api():
    c=dict(course=course,MOVES=MOVES,destination=destination,Counter=Counter,np=np)
    c['CANDIDATES']=tuple(tuple(next((i for i,m in enumerate(MOVES) if i>=4 and m.value==(a.value[0]+b.value[0],a.value[1]+b.value[1])),None)
                       for b in MOVES[:4]) for a in MOVES[:4])
    history112.extract(F/'service_diagonal_data.py',['combine','replay'],c)
    history112.extract(F/'service_window_profile.py',['observe','describe'],c)
    return SimpleNamespace(**c)
def leaf_rows(block):
    x=block['local'];a=block['action']
    tile=x[:,8:71].reshape(-1,9,7).argmax(-1)
    require(not (tile==0).any(),'visible window')
    valid=tile[:,[1,5,7,3]]>1
    test=(valid.sum(1)==1)&(x[:,71:80].argmax(1)!=8)&(a<4)&valid[np.arange(len(x)),a.clip(max=3)]
    return np.flatnonzero(test).tolist()
def source_turns(layout):
    if layout=='hist':
        previous=unpack_controls(OLD)['native']
        first=read(OREF/'expansion-result.json')['new_native_wins'];second=read(LREF/'complete.json')['additional_native']
        source=order_sources(first)
        tasks=native_input(read(CASES)['native'])
        require(source==read(XDAT/'banks.json')['added'],'phase1')
    else:
        previous=small_bank(layout)['native']
        exp=bundle(EXPAND,layout)[0];rep=bundle(REPEAT,layout)[0]
        first=exp['wins'];second=rep['wins'];source=order_sources(first)
        require(source==exp['order'] and sorted(second)==rep['order'],'order')
        tasks=native_input(bundle(LAYOUT,layout)[0]['family']['native'])
    old=sorted(previous)+source;ids=old+sorted(second)
    require(len(ids)==len(set(ids)) and set(ids)<=set(tasks),'disjoint ordered ids')
    require(len(second)>=25 and len({tasks[t]['family'] for t in second})>=4,'expansion gate')
    records={t:{k:v for k,v in row.items() if not k.startswith('source_')} for t,row in previous.items()}
    for t,v in {**first,**second}.items():records[t]=v['native']
    if layout=='hist':
        bank=read(IT/'banks.json')
        require(old==bank['old'] and ids==bank['old']+bank['added'],'L38 historical selection')
        for t in old:require(read(F/'trace-loops/cases'/(t+'.json'))['raw']==records[t],'early trajectory '+t)
    return tasks,ids,records,[len(previous),len(first),len(second)]
def build_turns(arm,folder):
    hist=arm=='hist'
    tasks,ids,original,counts=source_turns(arm)
    api=bend_api();diagonals={};visible={};changed=[];stats=Counter()
    for t in ids:
        r=original[t];alt,n=api.replay(tasks[t],r);vis=api.describe(tasks[t],alt)
        require(n==sum(int(c)>=4 for c in alt['commands'])-sum(int(c)>=4 for c in r['commands']),'diagonal count')
        diagonals[t]=alt;visible[t]=vis
        if n:changed.append(t)
        stats.update(raw=r['steps'],new=alt['steps'],switches=n,choice=int(any(d['choice'] and not d['center'] for d in vis.values())))
    require(len(changed)>=100,'diagonal gate')
    if hist:
        require(diagonals==read(DIAG/'traces.json') and json.loads(pack(visible))==read(POS)['details'],'diagonals or observations')
        require(stats['choice']==644 and stats['switches']==1749,'historical')
    material=dict(ids=ids,raw=original,diagonal=diagonals,sizes=counts,visible=visible,changed=changed,families=[tasks[t]['family'] for t in ids])
    trace=sha(pack(material));save(folder/'trips.z',zlib.compress(encode_material(material),4))
    print(utc(),arm,stats,counts,flush=True)
    family=Counter();leaf=[];tables={}
    code=sha(pack(seal_code(BEND_CODE)))
    for role,records in [('raw',original),('diagonal',diagonals)]:
        tables[role]=[];offset=0
        if role=='raw':
            steps=[(n,s) for n,s in zip(counts,[16,16,8])]
        else:steps=[(len(ids),8)]
        start=0
        for sector,(size,chunk) in enumerate(steps):
            for j in range(0,size,chunk):
                i=start+j;group=ids[i:start+min(j+chunk,size)]
                root=folder/role;path=root/(f'{i:04d}'+'.npz')
                note=path.with_suffix('.json')
                if note.exists():
                    row=read(note)
                    require(row['ids']==group and row['origin']==trace and row['code']==code and row['sha']==digest(path),'resume')
                else:
                    block=arrays(tasks,records,tasks,group,i,False)
                    short=dict(packed_grid=compact(block['grids']),**{k:block[k] for k in ['geometry','local','action','reward']})
                    prior=None
                    if hist:
                        part=j//chunk
                        if role=='diagonal':
                            ref=read(DIAG/'data.json')['shards'][part];file=DIAG/'shards'/ref['path'];data=short
                        elif sector==0:
                            ref=read(OLD/'native/bank.json')['shards'][part];file=OLD/'native'/f'{part:03d}.npz';data=block
                        elif sector==1:
                            ref=read(XDAT/'data.json')['new_shards'][part];file=XDAT/'data'/f'{part:02d}.npz';data=block
                        else:
                            ref=read(IT/'data.json')['groups']['added']['shards'][part];file=IT/'added'/f'{part:03d}.npz';data=short
                        require(digest(file)==ref.get('sha',ref.get('file')) and ref.get('ids',ref.get('tasks'))==group,'shard ids/hash')
                        compare_arrays(file,data);prior=digest(file)
                    at=leaf_rows(block) if role=='raw' else []
                    row=dict(ids=group,origin=trace,code=code,sha=save_np(path,short),reference=prior,n=len(block['action']),offset=offset,
                             file=path.name,leaves=at,departures=[int(block['action'][a]) for a in at])
                    save(note,row)
                require(offset==row['offset'] and row['n']==8*sum(records[t]['steps'] for t in group),'prefix')
                leaf.extend(offset+k for k in row['leaves']);family.update(row['departures'])
                tables[role].append(row);offset+=row['n']
                if len(tables[role])%8==1:print(utc(),arm,role,i,offset,flush=True)
            start+=size
        require(offset==8*stats['new' if role=='diagonal' else 'raw'],'complete')
    require(len(leaf)>0 and set(family)=={0,1,2,3} and len(set(family.values()))==1,'balanced')
    if hist:require(len(leaf)==436*8,'leaf count')
    result=dict(stats=stats,inputs=counts,leaf_count=len(leaf),changed=len(changed),sources=trace,leaf=sha(pack(leaf)),visible=sha(pack(visible)),
                shards={role:len(tables[role]) for role in tables})
    return dict(**material,leaf=leaf,blocks=tables),result
def bend_plan(hist):
    if hist:
        spec=dict(mode='archived control',trace='E-0112 historical W28 winners + phase 1 and 2',archive=digest(A/'seal.json'))
        files=[OLD/'verified.json',OLD/'selected.z',CASES,OREF/'expansion-result.json',LREF/'complete.json',DIAG/'traces.json',POS,
               XDAT/'data.json',IT/'banks.json',DIAG/'data.json',IT/'data.json',XDAT/'banks.json']
    else:
        spec=dict(mode='strict',inputs={p.name:read(p/'verified.json')['raw'] for p in (PACKED,LAYOUT,EXPAND,REPEAT)},gate='25 on 4 families in second expansion, 100 shortened, physical consistency')
        files=[A/'seal.json']
    return pin(bend_root(hist),spec,BEND_CODE+files)
def bend_root(hist):return X/'checks/bends'/digest(Path(__file__))[:10] if hist else BENDS
def bend_run(arm):
    cpu_only();hist=arm=='hist';root=bend_root(hist);folder=root/arm
    reg=digest(root/'registration.json');plan=read(root/'registration.json')
    for f,h in plan['source'].items():require(digest(D/f)==h,'registration')
    if not hist:
        opened=own_input(root,arm,[*layout_files(arm),*decision_files(arm),*layout_files(arm,EXPAND),*layout_files(arm,REPEAT),*peer_inputs(root,['complete'])])
        for p in (PACKED,LAYOUT,EXPAND,REPEAT):require(bundle(p,arm)[1]['raw']==plan['spec']['inputs'][p.name],'sealed sources')
    payload,detail=build_turns(arm,folder)
    if hist:
        save(root/'verified.json',dict(registration=reg,data=save(folder/'data.z',zlib.compress(encode_material(payload),3)),detail=detail))
        print(name(root),detail)
    else:
        save(folder/'reads.json',sorted(opened));close(root,arm,reg,payload,detail)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='control':bend_plan(True);bend_run('hist')
    elif mode=='run':bend_plan(False);run_pair(Path(__file__),BENDS,[])
    else:bend_run(mode)
