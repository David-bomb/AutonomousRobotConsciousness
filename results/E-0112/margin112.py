"""Recompute R44 forks and W45 targets on native training rows. No search outside the original prefixes."""
from activation112 import *
from maze.grid import destination
from policy_impl import MOVES
MARGIN=F/'margin44'
MARGIN_CODE=AXISFILES+[Path(__file__),*[F/(k+'.py') for k in ('service_margin44','service_cycle44','service_stuck_profile','teacher_fork_probe','service_margin_training','service_window_returns')]]
def margin_api():
    c=dict(course=course,MOVES=MOVES,destination=destination,encode=observation,batch=batch,torch=torch)
    for k,s in [('service_margin44','pick'),('service_stuck_profile','degrees'),('teacher_fork_probe','choose_many'),('service_cycle44','collect')]:
        history112.extract(F/(k+'.py'),s.split(),c)
    return SimpleNamespace(**c)
def checkpoint_trace(root,key,run,policy):
    f=root/(key+'.z');index=root/(key+'.json')
    if not index.exists():
        a=run()
        stamp=save(f,zlib.compress(encode_material(a),4))
        save(index,dict(hash=stamp,policy=policy))
    proof=read(index)
    require(proof['policy']==policy and proof['hash']==digest(f),'trace/actor '+key)
    return json.loads(zlib.decompress(f.read_bytes())),digest(index)
@torch.inference_mode()
def margin_bank(net,rows,folder,hist=False):
    require(len(rows)==960 and len({u['task_id'] for u in rows})==960 and all('train' in r['name'] for r in rows),'train')
    policy=sha(pack(dict(net=net_digest(net),rows=sha(pack(rows)),code=seal_code(MARGIN_CODE))))
    ns=margin_api();play=train_play();sources={};cases=[];base={};profiles={}
    for i in range(0,len(rows),32):
        part=rows[i:i+32]
        def run():
            rec=play(net,part)[0]
            choices=[ns.pick(net,row,r) for row,r in zip(part,rec,strict=True)]
            return [rec,choices]
        (trips,loc),sources['base'+str(i)]=checkpoint_trace(folder/'positions',str(i),run,policy)
        for u,r,q in zip(part,trips,loc,strict=True):
            t=u['task_id']
            require(r['name']==u['name'] and r['success']==q['success'],'base')
            profiles[t]=q
            base[t]=r
            for j in q['positions']:cases.append((t,u,r,int(j)))
        if not i%160:print(utc(),folder.name,'R44',i,len(cases),flush=True)
    if hist:
        control=read(MARGIN/'locations.json');ref=read(MARGIN/'result.json')
        require(digest(MARGIN/'locations.json')==ref['locations'],'reference')
        if control['profiles']!=profiles:
            d={t:[control['profiles'][t],q] for t,q in profiles.items() if q!=control['profiles'][t]}
            save(folder/'locations-diff.json',d)
            require(all(v['positions']==w['positions'] and v['count']==w['count'] and v['success']==w['success'] for v,w in d.values()),'R44 choices')
        require(control['events']==len(cases),'locations')
    save(folder/'profiles.json',profiles)
    counts=Counter();events=[]
    for i in range(0,len(cases),8):
        batch_cases=cases[i:i+8]
        block,sources['fork'+str(i)]=checkpoint_trace(folder/'forks',str(i),lambda:ns.collect(net,batch_cases),policy)
        if hist:
            p=MARGIN/(f'{i:04d}.json')
            require(digest(p)==ref['files'][p.name] and block==read(p),'historical actions or continuation '+str(i))
        for (t,row,r,j),a in zip(batch_cases,block,strict=True):
            rides=a['rides']
            require(t==a['task'] and j==a['step'] and len(rides)==8 and rides[a['greedy']]==r,'self actions')
            prefix=r['commands'][:j];labels=profiles[t]['positions'][str(j)]
            require(all(v['commands'].startswith(prefix+str(k)) and (.85<=v['actual_return']<=1. if v['success'] else v['actual_return']==0.) for k,v in enumerate(rides)),'fork label')
            values=[v['actual_return'] for v in rides]
            events.append(dict(id=t,step=j,labels=labels,action=a['greedy'],prefix=prefix,values=values))
            counts.update(states=1,episodes=len(rides),commands=sum(v['steps'] for v in rides),shared_prefix_commands=8*j,
                          baseline=int(r['success']),wins=sum(v['success'] for v in rides),informative=int(len(set(values))>1))
            for k in labels:counts[k]+=1
        if not i%128:print(utc(),folder.name,'R44 forks',i,len(cases),counts['wins'],flush=True)
    require(counts['first']==counts['uncertain'] and counts['first']>0,'pairs')
    if hist:
        for k in ('states','episodes','commands','shared_prefix_commands','baseline','wins'):
            require(counts[k]==ref['total'][k],k)
    return dict(trips=base,profiles=profiles,events=events,source=sources),dict(counts=counts,policy=policy,positions=sha(pack(profiles)),data=sha(pack(events)),source=sha(pack(sources)),wins=sum(v['success'] for v in base.values()))
def margin_check():
    cpu_only();root=X/'checks/margin'/digest(Path(__file__))[:10]
    spec=dict(scope='R44 control only',actor=digest(checked_index()['R44']),train=digest(CASES),archive=digest(A/'seal.json'))
    reg=pin(root,spec,[*MARGIN_CODE,MARGIN/'locations.json',MARGIN/'result.json'])
    material,detail=margin_bank(cpu_policy(archival('R44')),read(CASES)['native'],root,True)
    h=save(root/'data.z',zlib.compress(encode_material(material),4))
    save(root/'verified.json',dict(registration=reg,data=h,detail=detail))
    print(name(root),detail)
if __name__=='__main__':require(sys.argv[1]=='control','historical control');margin_check()
