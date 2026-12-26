"""Recollect the actual 1000 training-only service tasks per R48. Compare E-0111 archive before admitting a new producer."""
from shape112 import *
SKILL_MAPS=F/'service-skills-v1/train.json'
SKILL_RULE=F/'skillorder48/registration.json'
SERVICE=X/'fresh-service'
SKILL_CODE=SHAPECODE+[Path(__file__),act.T111/'service111.py',act.T111/'rebuild111.py',act.T111/'finish111.py',
                     F/'service_skillorder48.py',F/'service_detour48.py',SKILL_MAPS]
REFSK=act.T111/'service/archive'
def train_service():
    x=read(SKILL_MAPS)
    require(list(x)==['through','return','both-through','both-return','skip'] and all(len(g)==200 for g in x.values()),'service bands')
    rows=[r for group in x.values() for r in group]
    require(len({u['task_id']for u in rows})==1000 and all('train' in r['name'] for r in rows),'service only')
    return rows
def skill_api():
    g=dict(collections=collections,torch=torch,np=np,copy=copy,random=random,SEED=95002,Counter=Counter)
    history112.extract(act.T111/'service111.py','copyride fresh complete forks choose group'.split(),g)
    history112.extract(act.T111/'rebuild111.py',['check_tapes'],g)
    return SimpleNamespace(**g),SimpleNamespace(torch=torch,course=course,encode=observation,batch=batch)
def skill_ctrl():return X/'checks/skill-groups'/digest(Path(__file__))[:10]
def service_data(k,arm):
    require(k=='R48','teacher')
    base=skill_ctrl() if arm=='hist' else SERVICE
    if arm=='hist':
        proof=read(base/'verified.json')
        require(proof['data']==digest(base/'data.z') and proof['registration']==digest(base/'registration.json'),'service data')
        sample=json.loads(zlib.decompress((base/'data.z').read_bytes()))
    else:sample,proof=bundle(base,arm)
    dataset=read_probe(base/arm/'double.npz',sample['weights'])
    z={key:torch.from_numpy(v) for key,v in dataset.items()}
    require(sample['signature']==act.summary_tensor(z) and int(z['change'].sum())==2*len(sample['selected']),'teacher masks')
    return z,sample,proof
def group_counts(tables):
    a=Counter()
    for i,rec in enumerate(tables):
        a.update(rec['counts'])
        for z in rec['maps']:
            a.update(maps=1,native_steps=z['base']['steps'],native_wins=z['base']['success'],single=int(bool(z['single'] and z['single']['changes'])),
              unsolved=int(not z['single'] and bool(z['required'])),pivots=len(z['two']),single_trials=len(z['one']),
              single_wins=sum(o['success'] for _,_,o in z['one']),single_steps=sum(o['steps']for _,_,o in z['one']),
              single_new=sum(o['steps']-k for k,_,o in z['one']))
            alt=[(k,o)for _,_,part in z['two']for k,_,o in part]
            a.update(double_trials=len(alt),double_wins=sum(o['success']for k,o in alt),double_steps=sum(o['steps']for k,o in alt),
                     double_new=sum(o['steps']-k for k,o in alt),solved=int(any(o['success']for k,o in alt)))
    return a
def pick_double(api,e,net,rows,original,groups):
    data=original+[r for g in groups for r in g]
    x,act_,change,ranges=api.check_tapes(e,net,rows,data)
    require(len(data)==len(ranges),'training spans')
    labels={};selected=[];slices=[];seen=set();counts=Counter()
    for i,row in enumerate(data):
        if row['parent'] in seen:continue
        first,end,conflict=ranges[i]
        role='prior' if i<len(original) else 'double'
        if conflict:
            counts['self_conflict_'+role]+=1;continue
        extra={}
        for ix in range(first,end):
            key=sha(x[ix].numpy().tobytes());cmd=int(act_[ix])
            if labels.get(key,cmd)!=cmd or extra.get(key,cmd)!=cmd:
                counts['feature_conflict_'+role]+=1;break
            extra[key]=cmd
        else:
            labels.update(extra)
            if role=='double':
                seen.add(row['parent'])
                selected.append(row)
                slices.extend(range(first,end))
                counts[rows[row['parent']]['family']]+=1
            else:counts['prior']+=1
    require(len(seen)==len(selected)>0 and int(change[slices].sum())==2*len(seen),'eligible pairs')
    tensors=dict(head=x[slices],action=act_[slices],change=change[slices])
    return selected,tensors,dict(accepted=len(selected),prior_tapes=len(original),both_checked=len(data)-len(original),rows=len(slices),
                   solved=len(groups),by_family=counts)
@torch.inference_mode()
def service_build(folder,actor,anchor=False):
    api,e=skill_api();net=act.cuda_policy(actor);cpu=act.cpu_policy(actor)
    rows=train_service()
    policy=sha(pack(dict(actor=net_digest(net),maps=digest(SKILL_MAPS),seed=95002,source=seal_code(SKILL_CODE))))
    if anchor:
        v=read(REFSK/'verified.json')
        r=read(REFSK/'collected.json')
        require(v['collected']==digest(REFSK/'collected.json') and v['actor']==digest(checked_index()['R48']) and
           r['spec']==digest(REFSK/'spec.json') and read(REFSK/'spec.json')['train']==digest(SKILL_MAPS),'reference provenance')
    hashes={};original=[];groups=[];c=Counter()
    for j in range(0,1000,20):
        def run():return api.group(e,net,cpu,rows,list(range(j,j+20)))
        rec,hashes[str(j)]=mx.checkpoint_trace(folder/'groups',str(j),run,policy)
        if anchor:
            f=REFSK/'groups'/f'{j:04d}.json.gz'
            require(r['files'][f.name]==digest(f),'reference chunk')
            old=json.loads(gzip.decompress(f.read_bytes()))
            require(old['registration']==r['spec'] and old['start']==j and old['maps']==rec['maps'] and old['counts']==rec['counts'],'service block '+str(j))
        for i,item in enumerate(rec['maps'],j):
            row=rows[i];require(item['task']==row['task_id'] and len(item['one'])%7==0,'task')
            item['required']=row['required']
            if item['single']:
                original.append(dict(parent=i,task=item['task'],**item['single']))
            else:
                valid=[]
                for prev,c0,pool in item['two']:
                    for k,d,ride in pool:
                        if ride['success']:
                            require(prev<k and int(ride['commands'][prev])==c0 and int(ride['commands'][k])==d and row['required'],'mandatory service')
                            valid.append(dict(parent=i,task=item['task'],changes=[prev,k],ride=ride))
                if valid:groups.append(sorted(valid,key=lambda s:(-s['ride']['actual_return'],s['ride']['steps'])))
        c.update(group_counts([rec]))
        if not j%100:print(utc(),folder.name,j+20,'pairs',c['solved'],'wins',c['native_wins'],flush=True)
    require(c['maps']==1000 and c['solved']==len(groups),'collection totals')
    selected,z,stats=pick_double(api,e,net,rows,original,groups)
    stats['eligible']=c['unsolved']
    if anchor:
        require(c==r['counts'] and stats==v['result'],'historical workload')
        require(digest(REFSK/'selected.json')==v['selection'] and selected==read(REFSK/'selected.json'),'U46 winners')
        require(digest(REFSK/'double.pt')==v['data'],'reference tensor')
        high=torch.load(REFSK/'double.pt',map_location='cpu',weights_only=True)
        require(fingerprint(high)==fingerprint(z),'old U46 signals')
    h=save_np(folder/'double.npz',{k:t.numpy()for k,t in z.items()})
    return dict(blocks=hashes,selected=selected,weights=h,signature=act.summary_tensor(z),policy=policy),dict(actor=initial_weights(actor),
        counts=c,sample=stats,selection=sha(pack(selected)),network=h,blocks=sha(pack(hashes)))
def control_service():
    setup();root=skill_ctrl()
    spec=dict(scope='1000 same-actor R48 training records, no dev',actor=digest(checked_index()['R48']),archive=digest(A/'seal.json'),device=profile(torch))
    reg=pin(root,spec,SKILL_CODE+[REFSK/'verified.json',REFSK/'spec.json'])
    material,detail=service_build(root/'hist',archival('R48'),True)
    h=save(root/'data.z',zlib.compress(encode_material(material),4))
    save(root/'verified.json',dict(registration=reg,data=h,detail=detail))
    service_data('R48','hist')
    print(name(root),detail,flush=True)
def register_service():
    source=pair_input(pathspec('R48'))
    spec=dict(teacher=source,maps=digest(SKILL_MAPS),seed=95002,rule='E111 per-policy greedy+one+two, do not transfer old opportunities; conflict filter by action and public features.')
    return paired_register(SERVICE,spec,SKILL_CODE)
def execute_service(arm):
    setup();reg,spec=registered_spec(SERVICE)
    parent=pathspec('R48')
    opened=own_input(SERVICE,arm,[*plan_input(),*peer_inputs(SERVICE,['complete']),*packed_parent(parent,arm),SKILL_MAPS])
    first=source_receipt(parent,arm)
    require(spec['teacher']==receipt(first[0]) and spec['maps']==digest(SKILL_MAPS),'origin')
    payload,details=service_build(SERVICE/arm,first[1]['net'])
    save(SERVICE/arm/'reads.json',sorted(opened));close(SERVICE,arm,reg,payload,details)
    service_data('R48',arm)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='control':control_service()
    elif mode=='run':register_service();run_pair(Path(__file__),SERVICE,[])
    else:execute_service(mode)
