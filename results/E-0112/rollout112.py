from returns112 import *
VALUES=X/'rollout-values'
ROLL=F/'rollout-values'
ROLLOUT=('rollout-relative-clip','rollout-soft-improvement')
R_CODE=MC_CODE+[Path(__file__),*[F/(n+'.py') for n in ('first_correction','rollout_values','rollout_improvement')]]
def methods():
    ns=dict(course=course,batch=batch,encode=observation,torch=torch,np=np,ETA=.1)
    for k,names in [('first_correction','trial'),('rollout_values','replay_prefix visit points eight'),('rollout_improvement','objective')]:
        history112.extract(F/(k+'.py'),names.split(),ns)
    return SimpleNamespace(**ns)
def action_bank(root,reg,net,tasks,best):
    h=methods();totals=Counter();logs={};checked=0
    cols={k:[] for k in ('grids','geometry','local','old','returns','parent','index')}
    for parent,tid in enumerate(sorted(tasks)):
        row=tasks[tid];archive=best.get(tid)
        cache={};cases=[];path=root/'cases'/(tid+'.z')
        if path.with_suffix('.json').is_file():
            receipt1=read(path.with_suffix('.json'))
            require(receipt1['hash']==digest(path) and receipt1['registration']==reg and receipt1['task']==tid,'wrong cached map or teacher')
            cases=json.loads(zlib.decompress(path.read_bytes()))
        else:
            for idx,kind in sorted(h.points(net,row,archive,cache).items()):
                prefix=archive['commands'][:idx] if archive else ''
                _,run=h.eight(net,row,prefix,cache)
                if kind=='first-difference':
                    alt=h.trial(net,row,archive,idx)
                    require(alt['decision']['index']==idx and run['rides'][run['greedy']]==alt['baseline'] and
                        run['rides'][int(archive['commands'][idx])]==alt['changed'],'intervention mismatch')
                    run['independent']=alt
                cases.append(dict(index=idx,kind=kind,**run))
            digest1=save(path,zlib.compress(pack(cases),3))
            save(path.with_suffix('.json'),dict(hash=digest1,task=tid,registration=reg))
        logs[tid]=digest(path.with_suffix('.json'))
        for case in cases:
            checked+=int('independent' in case)
            ride=course.CourseRide(row);h.replay_prefix(ride,case['prefix'])
            grid,geometry,local=observation(ride.view())
            canvas=np.zeros((SIDE,SIDE),dtype=np.uint8)
            canvas[:grid.shape[0],:grid.shape[1]]=grid
            reward=[u['actual_return'] for u in case['rides']]
            prior=case['old'];greedy=case['greedy']
            require(len(reward)==len(prior)==8 and greedy==np.argmax(prior),'pilot')
            require(all((v==0)==(not r['success']) for v,r in zip(reward,case['rides'],strict=True)),'terminal return')
            for k,v in zip(cols,(canvas,geometry,local,prior,reward,parent,case['index']),strict=True):cols[k].append(v)
            totals.update(points=1,rides=8,commands=sum(r['steps'] for r in case['rides']),correctable=int(reward[greedy]==0 and max(reward)>0),
                              greedy_wins=int(reward[greedy]>0),hopeless_under_greedy_suffix=int(max(reward)==0),all_win=int(min(reward)>0))
        if (parent+1)%40==0:print(utc(),root.name,parent+1,totals['correctable'],flush=True)
    data={k:np.asarray(v,dtype=t) for (k,v),t in zip(cols.items(),('u1','i2','f4','f4','f4','i2','i4'),strict=True)}
    return data,dict(counts=totals,source=save(root/'cases.json',logs),paired=checked,support=totals['correctable']>=87,data=save_np(root/'train.npz',data))
def test_rollout():
    cpu_only();root=X/'checks/rollout'/digest(Path(__file__))[:10]
    reg=pin(root,dict(scheme='per action greedy suffix, 960 maps, compare earliest fork',seed=95002),
            [*R_CODE,CASES,checked_index()['D25'],OLD/'selected.z',ROLL/'data.json',ROLL/'train.npz'])
    data,s=action_bank(root,reg,mknet(archival('D25')),native_input(read(CASES)['native']),unpack_controls(OLD)['native'])
    print(name(root),s,flush=True)
    ref=read(ROLL/'data.json')
    require(s['counts']==ref['totals'] and digest(ROLL/'train.npz')==ref['data'] and s['support'],'pilot')
    compare_arrays(ROLL/'train.npz',data)
    save(root/'verified.json',s)
def register_rollout():
    proof=X/'checks/rollout'/digest(Path(__file__))[:10]/'verified.json'
    spec=dict(scheme='per action greedy suffix, 960 maps, compare earliest fork',seed=95002,actor=pair_input(PARENT25),
        layout=read(LAYOUT/'verified.json')['raw'],source=read(PACKED/'verified.json')['detail']['data'],control=digest(proof))
    paired_register(VALUES,spec,[*R_CODE,proof])
def own_rollout(arm):
    setup();reg,spec=registered_spec(VALUES)
    opened=own_input(VALUES,arm,[*packed_parent(PARENT25,arm),*layout_files(arm),*decision_files(arm),*peer_inputs(VALUES,['complete'])])
    m,st=source_receipt(PARENT25,arm)[:2]
    info,v=bundle(LAYOUT,arm)
    require(v['raw']==spec['layout'] and spec['actor']==receipt(m) and spec['source']==digest(PACKED/arm/'selected.z'),'binding')
    data,r=action_bank(VALUES/arm,reg,mknet(st['net']),native_input(info['family']['native']),small_bank(arm)['native'])
    save(VALUES/arm/'read-set.json',sorted(opened))
    close(VALUES,arm,reg,r,r)
    require(r['support'],'87 correctable states required')
class PolicyImprovement:
    def __init__(self,key,arm):
        self.items=[key];self.key=key.removeprefix('rollout-')
        r,_=bundle(VALUES,arm);p=VALUES/arm/'train.npz'
        require(r['support'] and r['data']==digest(p),'values')
        self.items.append(r['data'])
        with np.load(p,allow_pickle=False) as z:self.data={k:z[k] for k in z.files}
        old=self.data['old'];reward=self.data['returns']
        self.eligible=np.flatnonzero((reward[np.arange(len(old)),old.argmax(1)]==0)&(reward.max(1)>0))
        require(len(self.eligible)==r['counts']['correctable'] and len(self.eligible)>=87,'eligible')
        self.f=methods().objective
    def pick(self,rng):return np.concatenate((rng.choice(self.eligible,32),rng.integers(len(self.data['parent']),size=32)))
    def loss(self,net,idx):
        t=lambda k,d:torch.as_tensor(self.data[k][idx],dtype=d,device='cuda')
        scores=net(t('grids',torch.uint8),t('geometry',torch.long),t('local',torch.float32))
        return self.f(scores,t('old',torch.float32),t('returns',torch.float32),self.key)
if __name__=='__main__':
    if sys.argv[1]=='control':test_rollout()
    elif sys.argv[1]=='run':register_rollout();run_pair(Path(__file__),VALUES,[])
    else:own_rollout(sys.argv[1])
