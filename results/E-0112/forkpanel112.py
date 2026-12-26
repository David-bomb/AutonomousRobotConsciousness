"""H-04. Execute first-order counterfactuals of one policy; keep missing observations distinct from failures."""
from liveviews112 import *
import itertools
FORKS=X/'fresh-forks'
FOR_FILES=P_CODE_LATE+[Path(__file__),D/'maze/environment.py',D/'maze/memory.py',e(95)/'runtime.py']
def fork_root(k,hist):
    return X/'checks/late-forks'/digest(Path(__file__))[:10]/k if hist else FORKS/k
def mask_for(k,z):
    q=z['q'].numpy();a=z['action'].numpy();start=z['step'].numpy()==0
    if k=='A47':allowed=np.repeat(~z['won'].numpy()[:,None],8,1)
    elif k=='S47':allowed=(q.max(1,keepdims=True)-q<=.25)|start[:,None]
    else:
        env=dict(np=np,GAP=.50)
        history112.extract(F/'service_post48.py',['mask'],env)
        allowed=env['mask'](dict(q=q,step=z['step'].numpy(),action=a))
    allowed[np.arange(len(q)),a]=False
    require(k=='A47' or (allowed[start].sum(1)==7).all(),'first')
    require(k!='A47' or int(allowed.sum())==int((~z['won']).sum())*7,'all failed')
    return allowed
def duplicate(base):
    obj=copy.copy(base)
    obj.env=copy.copy(base.env);obj.env._memory=copy.copy(base.env._memory)
    obj.seen=base.seen.copy();obj.services=base.services.copy();obj.trace=base.trace.copy()
    require(obj.view()==base.view() and obj.trace==base.trace,'fork state')
    return obj
def finish_cycle(sim,j):
    # The observer state is exactly equal to an earlier state on this deterministic greedy suffix.
    # Run every real step and all real terminal conditions. Only repeated rendering/coverage are omitted.
    # Every visited square in the cycle has already been observed. No goal is on the cycle.
    seq=[a-48 for a in sim.trace[j:]]
    require(seq and j<sim.env.steps and sim.env.steps==len(sim.trace),'repeat')
    before=sim.env.steps
    sim.env._observe=lambda:None
    sim.observe_area=lambda:None
    try:
        for a in itertools.cycle(seq):
            if sim.step(a)[1]:break
    finally:
        del sim.env._observe,sim.observe_area
    require(not sim.total and sim.env.steps==len(sim.trace) and sim.env.steps<=sim.env.limit,'cycle terminal')
    return sim.env.steps-before
def check_replay(row,r):
    sim=course.CourseRide(row)
    for n,c in enumerate(r['commands'],1):
        require(sim.step(int(c))[1]==(n==r['steps']),'trip terminal')
    require(sim.record()==r,'full physical record')
def collect_one(ns,net,row,tape,allowed,tag):
    base=course.CourseRide(row);cache={};out=[];events=[]
    unique=len(allowed)
    for j,c in enumerate(tape['commands']):
        view=base.view()
        if j<unique:
            require(view not in cache,'early repeat')
            cache[view]=int(c)
            for a in np.flatnonzero(allowed[j]).tolist():
                require(a!=int(c),'greedy alternate')
                fork=duplicate(base)
                events.append((j,a,fork,fork.step(a)[1]))
        require(int(c)==cache[view] and base.step(int(c))[1]==(j+1==tape['steps']),'greedy prefix')
    require(base.record()==tape,'greedy baseline')
    if not events:return [],dict(cycle_commands=0,cycles=0,views=0,checks=0)
    # No stochasticity, one action per public view. Never share the cache across maps or actors.
    block=84 if tag=='A47' else len(events)
    cycles=tail=checked=0
    for i in range(0,len(events),block):
        part=events[i:i+block];active=[(sim,{}) for _,_,sim,done in part if not done]
        while active:
            views=[sim.view() for sim,_ in active]
            ns.choose_many(net,views,cache)
            keep=[]
            for (sim,seen),view in zip(active,views,strict=True):
                if view in seen:
                    cycles+=1;tail+=finish_cycle(sim,seen[view]);continue
                seen[view]=sim.env.steps
                if not sim.step(cache[view])[1]:keep.append((sim,seen))
            active=keep
        for j,a,sim,_ in part:
            rec=sim.record()
            require(rec['commands'].startswith(tape['commands'][:j]+str(a)) and rec['steps']==len(rec['commands']),'command path')
            require(.85<=rec['actual_return']<=1 if rec['success'] else rec['actual_return']==0.,'reward')
            if rec['success'] or not checked:
                check_replay(row,rec);checked+=1
            out.append([j,a,rec])
    return out,dict(cycle_commands=tail,cycles=cycles,views=len(cache)-unique,checks=checked)
def check_trips(k,i,rec,base,row,hashes,first):
    if k=='A47' and base['success']:
        require(not rec,'A47 winner');return
    f=P_REF[k]/f'{i:04d}.json.gz'
    require(digest(f)==hashes[f.name],'reference')
    v=json.loads(gzip.decompress(f.read_bytes()))
    require(v['task']==row['task_id'],'task')
    old=v['records']
    if k=='A47':
        require(all(choices[int(base['commands'][j])]==base for j,choices in zip(v['steps'],old,strict=True)),'greedy validation')
        old=[[j,a,t] for j,choices in zip(v['steps'],old,strict=True) for a,t in enumerate(choices) if a!=int(base['commands'][j])]
    elif k=='W48':
        old=[[0,a,t] for a,t in enumerate(first[i]['rides']) if a!=first[i]['greedy']]+old
    if old!=rec:
        diff=next(((a,b) for a,b in itertools.zip_longest(old,rec) if a!=b))
        p=fork_root(k,True)/'mismatch'/f'{i}.json'
        save(p,dict(old=diff[0],fresh=diff[1]))
        raise ValueError(f'{k} commands {i} {p}')
def normalized_values(k,z,raw,allowed,tapes):
    v=raw.copy();a=z['action'].numpy();idx=z['index'].numpy()
    beg=np.where(z['step'].numpy()==0)[0];end=np.r_[beg[1:]-1,len(idx)-1]
    require(np.array_equal(idx[beg],np.arange(960)) and np.array_equal(z['step'].numpy(),np.arange(len(idx))-beg[idx]),'prefix')
    require(not v[np.arange(len(a)),a].any() and not v[~allowed].any(),'unmeasured')
    executed=np.asarray([u['actual_return'] for u in tapes],dtype=np.float32)
    archive=v.copy()
    if k!='A47':archive[end,a[end]]=executed
    if k=='S47':v[z['won'].numpy()]=0
    v[end,a[end]]=executed
    require(np.array_equal(v[end,a[end]]>0,[bool(u['success']) for u in tapes]),'success labels')
    require(int((v[np.arange(len(a)),a]>0).sum())==int((executed>0).sum()),'terminal-only greedy')
    return archive,v
@torch.inference_mode()
def prepare_forks(k,arm,weights,rows,folder,quick=None):
    z,tapes,info=view_data(k,arm)
    require(info['parent']==initial_weights(weights) and info['inputs']==sha(pack(rows)),'fork parent')
    net=act.cpu_policy(weights);ns=mx.margin_api()
    require(torch.equal(net.head(z['head']).argmax(1),z['action']),'policy labels')
    allowed=mask_for(k,z)
    key=sha(pack(dict(panel=info,teacher=net_digest(net),mask=fingerprint(torch.from_numpy(allowed)),source=seal_code(FOR_FILES))))
    if arm=='hist':
        ref=read(P_REF[k]/'result.json')
        require(ref['registration']==digest(P_REF[k]/'registration.json'),'reference')
        first=load_first() if k=='W48' else None
    periods=np.where(z['step'].numpy()==0)[0];end=np.r_[periods[1:],len(allowed)]
    raw=np.zeros_like(z['q'].numpy());counts=Counter();hashes={}
    for i,(row,tape) in enumerate(zip(rows,tapes,strict=True)):
        if quick is not None and i not in quick:continue
        region=slice(periods[i],end[i]);mask=allowed[region]
        def run():
            v,stats=collect_one(ns,net,row,tape,mask,k)
            if arm=='hist':check_trips(k,i,v,tape,row,ref['files'],first)
            return [v,stats]
        (trips,stats),hashes[str(i)]=mx.checkpoint_trace(folder/'rides',str(i),run,key)
        require([r[:2]for r in trips]==np.argwhere(mask).tolist(),'alternatives')
        counts.update(stats);counts.update(maps=1,positive_original=tape['success'])
        for j,a,r in trips:
            raw[periods[i]+j,a]=r['actual_return']
            counts.update(alternatives=1,commands=r['steps'],shared_prefix=int(j),wins=r['success'])
            kind='retain' if tape['success'] else 'rescue'
            counts.update({kind+'_attempt':1,kind+'_win':r['success'],kind+'_later_win':int(j>0)*r['success']})
        if not i%20 or quick is not None:print(utc(),k,arm,i,counts['alternatives'],counts['commands'],counts['wins'],flush=True)
    if quick is not None:return
    archive,values=normalized_values(k,z,raw,allowed,tapes)
    if arm=='hist':
        p=P_REF[k]/'returns.npy'
        require(digest(p)==ref['data'] and np.array_equal(np.load(p,allow_pickle=False),archive),'archived raw targets '+k)
        require(all(ref['counts'][key]==counts[key] for key in ('alternatives','commands','shared_prefix','wins')),'physical counts')
    require(int(allowed.sum())==counts['alternatives'] and int((raw>0).sum())==counts['wins'],'counts')
    data=save_np(folder/'targets.npz',dict(raw=raw,targets=values,mask=allowed))
    return dict(blocks=hashes,targets=data,panel=info,policy=key),dict(counts=counts,target_file=data,signature=sha(pack(hashes)),
           unobserved=int(7*len(raw)-allowed.sum()),raw_positive=int((raw>0).sum()),target_positive=int((values>0).sum()),
           ignored_on_winners=int((raw[z['won'].numpy()]>0).sum()) if k=='S47' else 0)
def hist_forks(k,quick=False):
    cpu_only();root=fork_root(k,True);actor=PV[k]
    spec=dict(k=k,actor=digest(checked_index()[actor]),views=digest(profile_base(k,True)/'verified.json'),train=digest(CASES),archive=digest(A/'seal.json'),
         rule='All measured alternatives, all physical steps, every success replayed, no greedy override after first fork.')
    reg=pin(root,spec,FOR_FILES+[P_REF[k]/'result.json'])
    if (root/'verified.json').is_file():return
    selection=[0,1,7,30,51,116,304,512,765,959] if quick else None
    r=prepare_forks(k,'hist',archival(actor),read(CASES)['native'],root/'hist',selection)
    if quick:return
    payload,details=r
    h=save(root/'data.z',zlib.compress(encode_material(payload),4))
    save(root/'verified.json',dict(registration=reg,data=h,detail=details));print(k,details,flush=True)
def register_forks(k):
    spec=dict(key=k,actor=PV[k],source=pair_input(pathspec(PV[k])),maps=read(LAYOUT/'verified.json')['raw'],
              panel=read(profile_base(k,False)/'verified.json')['raw'],rule='all first-order alternatives. S47 rescue. W48 gap .50 + second. All successes replayed.')
    return paired_register(fork_root(k,False),spec,FOR_FILES+raw_inputs())
def new_forks(k,arm):
    setup();root=fork_root(k,False);reg,spec=registered_spec(root)
    parent=pathspec(PV[k])
    opened=own_input(root,arm,[*raw_inputs(),*layout_files(arm),*plan_input(),*peer_inputs(root,['complete']),*packed_parent(parent,arm),*view_files(k,arm)])
    first=source_receipt(parent,arm)
    require(spec['actor']==PV[k] and receipt(first[0])==spec['source'] and spec['panel']==bundle(profile_base(k,False),arm)[1]['raw'],'wrong parent')
    rows,layout=bundle(LAYOUT,arm)
    require(layout['raw']==spec['maps'],'data')
    payload,details=prepare_forks(k,arm,first[1]['net'],rows['family']['native'],root/arm)
    save(root/arm/'reads.json',sorted(opened));close(root,arm,reg,payload,details)
def fork_files(k,arm):
    root=fork_root(k,False)
    return layout_files(arm,root)+[root/arm/'targets.npz']
def read_forks(k,arm):
    base=fork_root(k,arm=='hist')
    if arm=='hist':
        seal=read(base/'verified.json')
        require(seal['registration']==digest(base/'registration.json') and seal['data']==digest(base/'data.z'),'source')
        payload=json.loads(zlib.decompress((base/'data.z').read_bytes()))
    else:payload,seal=bundle(base,arm)
    z,tapes,panel=view_data(k,arm)
    require(payload['panel']==panel,'panel')
    targets=read_probe(base/arm/'targets.npz',payload['targets'])
    require(np.array_equal(mask_for(k,z),targets['mask']),'mask')
    _,v=normalized_values(k,z,targets['raw'],targets['mask'],tapes)
    require(np.array_equal(v,targets['targets']),'final labels')
    return z,targets,seal['detail']
if __name__=='__main__':
    labels,mode=sys.argv[1:3]
    for k in labels.split(','):
        if mode in ('control','quick'):hist_forks(k,mode=='quick')
        elif mode=='run':register_forks(k);run_pair(Path(__file__),fork_root(k,False),[k])
        else:new_forks(k,mode)
