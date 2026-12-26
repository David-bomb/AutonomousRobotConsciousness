from extend112 import *
MC=X/'mc-returns'
REF=F/'return-pretraining'
MC_CODE=XCODE+[Path(__file__),*[F/(n+'.py') for n in ('achieved_returns','return_pretraining','conservative_returns')]]
MCP={'return-mc':[512],'conservative-mc':[512,2048,8192]}
MCNS=dict(F=torch.nn.functional,course=course,np=np,random=random,GAMMA=.99,SAMPLES=12,encode=observation)
for _name,_sym in [('achieved_returns','examples'),('return_pretraining','returns'),('conservative_returns','objective')]:
    history112.extract(F/(_name+'.py'),[_sym],MCNS)
def q4(tape,native,goals):
    groups={}
    for g in tape:
        t=g['task']
        if t in native and t not in groups:groups[t]=g
        if len(groups)==len(native):break
    require(len(groups)==960 and all(goals['first'][t]==g['group'] and len(g['rides'])==4 for t,g in groups.items()),'quartets')
    return groups
def generate_mc(root,native,goals,groups,control):
    by=defaultdict(list)
    for pool in goals['bank'].values():
        for r in pool:by[goals['sources'][r['task_id']]['task']].append(r)
    ids=sorted(native);manifest=[];total=Counter()
    if control:ref=read(REF/'data.json')
    for offset in range(0,len(ids),32):
        i=offset//32;count=Counter();receipts=[];chunk=[]
        for idx,t in enumerate(ids[offset:offset+32],offset):
            orig=native[t]
            for j,r in enumerate(groups[t]['rides']):
                walk=course.CourseRide(orig);hits={}
                for n,action in enumerate(r['commands'],1):
                    walk.step(int(action));hits.setdefault(walk.env.position,n)
                require(walk.record()==r,'original commands')
                count['verified_archive_commands']+=r['steps']
                for aug,row in [(0,orig),*((1,q) for q in by[t])]:
                    key='achieved' if aug else 'original'
                    if aug:
                        goal=course.locate(row['grid'],'B')
                        if goal not in hits and r['success']:
                            count['truncated_excluded']+=1;continue
                        n=hits.get(goal,r['steps'])
                    else:n=r['steps']
                    selected,rr=MCNS['examples'](row,r,n,f"E103-MC/{row['task_id']}/{j}")
                    require((rr['success']==(goal in hits)) if aug else (rr==r),'MC labels')
                    G=rr['actual_return'];count[key+'_rides']+=1;count[key+'_commands']+=n
                    count[key+'_wins']+=int(rr['success']);count[key+'_states']+=len(selected)
                    receipts.append((row['task_id'],t,groups[t]['group'],j,n,rr['status'],G))
                    chunk.extend((*item,G,aug,idx) for item in selected)
        grids=np.zeros((len(chunk),SIDE,SIDE),dtype=np.uint8)
        for k,r in enumerate(chunk):
            g=r[0];grids[k,:g.shape[0],:g.shape[1]]=g
        data=dict(grids=grids)
        for k,dtype,v in zip(('geometry','local','action','remaining','reward','augmented','parent'),
                            ('i2','f4','u1','i4','f4','u1','i2'),list(zip(*chunk))[1:],strict=True):
            data[k]=np.asarray(v,dtype=dtype)
        if control:
            rec=ref['shards'][i];p=REF/'shards'/f'{i:02}.npz'
            require(digest(p)==rec['data'] and rec['counts']==count,'MC proof')
            compare_arrays(p,data)
        data['packed_grid']=compact(data.pop('grids'))
        data['target']=MCNS['returns'](data['reward'],data['remaining'])
        require(np.all((data['target']>=0.)&(data['target']<=data['reward'])),'discount')
        proof=save_np(root/'part'/f'{i:02}.npz',data)
        h=save(root/'part'/f'{i:02}.z',zlib.compress(pack(receipts),3))
        manifest.append(dict(n=len(grids),data=proof,labels=h,counts=dict(count),targets=sha(data['target'].tobytes())))
        total.update(count)
        if i%5==4:print(utc(),root.name,i,sum(z['n'] for z in manifest),flush=True)
    require(total['original_rides']==3840,'parent coverage')
    if control:require(ref['totals']==dict(total),'reference')
    return dict(ids=ids,shards=manifest,counts=dict(total))
def history_mc():
    cpu_only();root=X/'checks/mc'/digest(Path(__file__))[:10]
    pin(root,dict(scheme='0.99 full return with no incomplete trajectories',basis=digest(OLD/'selected.z'),training=960),
         [*MC_CODE,CASES,REF/'data.json',OLD/'selected.z',X/'resolved.json'])
    native=native_input(read(CASES)['native']);goals=unpack_controls(OLD)['goals']
    source=q4(historical_tape(FAM+'-r2',720896),native,goals)
    data=generate_mc(root,native,goals,source,True)
    save(root/'verified.json',dict(file=save(root/'bank.json',data),stats=data['counts']))
    print(name(root),data['counts'])
def mc_reg():
    proof=X/'checks/mc'/digest(Path(__file__))[:10]/'verified.json'
    spec=dict(scheme='4 original attempts per start, no truncated goals, discount .99, 12 states per run at most',
        parent=pair_input(verified_transfer(HEAD,FAM+'-r2',dict(cutoffs())[FAM+'-r2'])),source=read(PACKED/'verified.json')['detail']['data'],
        layout=read(LAYOUT/'verified.json')['raw'],hist=digest(proof))
    paired_register(MC,spec,MC_CODE+[X/'resolved.json',proof])
def actual_mc(arm):
    setup();reg,spec=registered_spec(MC)
    origin=verified_transfer(HEAD,FAM+'-r2',dict(cutoffs())[FAM+'-r2'])
    opened=own_input(MC,arm,[*packed_parent(origin,arm),*layout_files(arm),*decision_files(arm),*peer_inputs(MC,['complete'])])
    m,_,tape,_=source_receipt(origin,arm)
    info,r=bundle(LAYOUT,arm)
    require(r['raw']==spec['layout'] and spec['parent']==receipt(m) and digest(PACKED/arm/'selected.z')==spec['source'],'mc')
    native=native_input(info['family']['native'])
    goals=small_bank(arm)['goals']
    groups=q4(map(json.loads,tape.splitlines()),native,goals)
    data=generate_mc(MC/arm,native,goals,groups,False)
    save(MC/arm/'read-set.json',sorted(opened));close(MC,arm,reg,data,data['counts'])
class Returns:
    def __init__(self,key,arm):
        self.key=key
        data,v=bundle(MC,arm)
        self.items=[key,v['raw']]
        allcols=defaultdict(list)
        for i,s in enumerate(data['shards']):
            p=MC/arm/'part'/f'{i:02}.npz'
            require(digest(p)==s['data'],'MC bank')
            with np.load(p,allow_pickle=False) as z:
                for k in z.files:allcols[k].append(z[k])
        self.data={k:np.concatenate(v) for k,v in allcols.items()}
        self.ids=[np.flatnonzero(self.data['augmented']==i) for i in (0,1)]
        require(all(len(s)>0 for s in self.ids),'target support')
    def pick(self,pair):
        return np.concatenate([g.choice(x,48) for g,x in zip(pair,self.ids,strict=True)])
    def loss(self,net,idx):
        t=lambda k,d:torch.as_tensor(self.data[k][idx],dtype=d,device='cuda')
        scores=net(torch.as_tensor(unpack_grid(self.data['packed_grid'][idx]),device='cuda'),t('geometry',torch.long),t('local',torch.float32))
        a=t('action',torch.long);y=t('target',torch.float32)
        if self.key=='return-mc':return torch.nn.functional.smooth_l1_loss(scores.gather(1,a[:,None])[:,0],y)
        return MCNS['objective'](scores,a,y,.2)[0]
class ReturnFit(Fitting):
    def __init__(self,weights):
        super().__init__(weights)
        self.rng2=np.random.default_rng(95003)
    def state(self):
        st=super().state();st['queue']['rng2']=copy.deepcopy(self.rng2.bit_generator.state)
        return st
    def restore(self,st):
        self.rng2.bit_generator.state=st['queue']['rng2']
        super().restore(st)
    def step_once(self,data):
        adapter=SimpleNamespace(pick=lambda _:data.pick((self.rng,self.rng2)),loss=data.loss)
        return super().step_once(adapter)
if __name__=='__main__':
    if sys.argv[1]=='control':history_mc()
    elif sys.argv[1]=='run':mc_reg();run_pair(Path(__file__),MC,[])
    else:actual_mc(sys.argv[1])
