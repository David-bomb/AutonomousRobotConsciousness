"""S37, H29, S38 and the two other supervised forebears of the side bank."""
from paired112 import *
LEARN=X/'students'
SIDESET=X/'side'
BUDGETS=dict(S37=[128,512,2048],H29=[32,128,512,2048],S38=[16,64,128,512,2048],prior=[32,128,512],chosen=[32,128])
USES={'S37':128,'H29':2048,'S38':2048,'prior':512,'chosen':128}
PREP={'H33':'H29','prior-online':'prior','chosen-online':'chosen'}
ONLINE_KEYS={k:'grpo-g4-suffix-policy-'+('hard' if k=='H33' else v)+'-s95002-elite-transfer' for k,v in PREP.items()}
STUDENT_CODE=P_CODE+[Path(__file__),*[F/(k+'.py') for k in ('paired_policy_student','consensus_student','paired_orientation_student','side_passage_student')]]
def own_graduate(key):
    if key in ONLINE_KEYS:return verified_transfer(LEARN/key,ONLINE_KEYS[key],4096)
    return LEARN/key,tagfit(key,USES[key]),'updates',USES[key]
def stage_for(key):return 'second' if key=='S38' else 'first'
def selected_parent(key):
    if key in PREP:return own_graduate(PREP[key])
    if key=='S38':return own_graduate('S37')
    return transfer_input('A11')
def teacher_files(base,arm):
    feed=base/arm
    return [base/'registration.json',*peer_inputs(base,['complete']),feed/'done.json',feed/'result.json',
            *[p for p in (feed/'tasks').iterdir() if p.suffix in ('.npz','.json')]]
def own_teacher(stage,arm):
    base=PAIRS/stage
    v=read(base/arm/'done.json')
    require(v['registration']==digest(base/'registration.json') and all(v==read(p) for p in peer_inputs(base,['complete'])),'teachers')
    require(v['result']==digest(base/arm/'result.json') and not v['issues'],'receipt')
    return base/arm,v
def label_bank(root,key,hist=False):
    meta=read(root/'result.json')
    require(not meta['fail'] and digest(root.parent/'registration.json')==meta['plan'],'pair registration')
    rows=meta['order'] if key=='S38' else sorted(meta['order'])
    if hist:
        ref=F/('second-policy-decisions' if key=='S38' else 'paired-policy-student')/'data.json'
        require(rows==[s['task'] for s in read(ref)['shards']],'order')
    ns=dict(np=np,BATCH=96,torch=torch,base_draw=OFF['draw'])
    history112.extract(F/'paired_policy_student.py',['draw'],ns)
    ns['paired']=SimpleNamespace(draw=ns['draw'])
    history112.extract(F/'consensus_student.py',['cross_entropy'],ns)
    strata=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    parts=defaultdict(list);aug=defaultdict(list);where=[];count=0
    target=key if key in ('prior','chosen') else 'hard'
    ids=[]
    for tid in rows:
        path=root/'tasks'/(tid+'.json')
        require(digest(path)==meta['files'][tid],'label manifest')
        c=read(path);p=path.with_suffix('.npz')
        require(c['tid']==tid and digest(p)==c['sha'],'NPZ manifest')
        with np.load(p,allow_pickle=False) as x:
            for k in ('packed_grid','geometry','local',target,'weight'):parts[k].append(x[k])
            if key=='S37' and 'aug_action' in x.files:
                for k in ('packed_grid','geometry','local','action','weight'):aug[k].append(x['aug_'+k])
        for t in c['tags']:
            kind='anchor' if t['kind']=='anchor' else t['winner']
            strata[kind][meta['labels']['new'][tid]['family']][tid].append(len(where))
            ids.append([tid,kind])
            where.append(count if kind!='anchor' else -1)
            if kind!='anchor':count+=8
    groups={k:[[tasks[t] for t in sorted(tasks)] for _,tasks in sorted(faml.items())] for k,faml in strata.items()}
    require(all(groups.get(k) for k in ('anchor','old','new')),'empty training stratum')
    return ns,parts,aug,where,count,target,groups,ids
class Student:
    def __init__(self,native,root,key,side=None,hist=False):
        ns,parts,aug,where,count,target,groups,self.ids=label_bank(root,key,hist)
        self.items=[native.id,digest(root/'result.json'),key]
        n=len(where)
        self.width=native.n;self.offset=n+native.n;self.parents=[]
        self.params=(native.options,native.edge,native.n,groups)
        cols={k:np.concatenate(v) for k,v in parts.items()}
        require(len(cols[target])==n,'mapping')
        table=[np.eye(8,dtype=np.float32),cols[target]]
        data={k:[native.v[k],cols[k]] for k in ('packed_grid','geometry','local')}
        data['reward']=[native.v['reward'],cols['weight']]
        data['action']=[native.v['action'].astype(np.int32),8+np.arange(n,dtype=np.int32)]
        if key=='S37':
            extra={k:np.concatenate(v) for k,v in aug.items()}
            require(len(extra['action'])==count,'symmetries')
            ind=np.array(where,dtype=np.int32)
            ind[ind!=-1]+=self.offset
            self.params=(self.params,ind)
            history112.extract(F/'paired_orientation_student.py',['draw'],ns)
            data['action'].append(extra['action'])
        elif key=='S38':
            v=read(side/'result.json');self.items.append(digest(side/'result.json'))
            p=side/'native-states.npz';require(v['file']==digest(p),'side bank')
            with np.load(p,allow_pickle=False) as z:extra={k:z[k] for k in z.files}
            self.parents=v['parents']
            by={True:defaultdict(list),False:defaultdict(list)}
            for i,h in enumerate(self.parents):by[h['helpful']][h['family']].append(i)
            buckets=[[q[k] for k in sorted(q)] for q in (by[True],by[False])]
            require(all(buckets) and len(extra['prior'])==8*len(self.parents),'empty side class or orientation')
            self.params=(self.params,self.offset,buckets)
            history112.extract(F/'side_passage_student.py',['draw'],ns)
            table.append(extra['prior'])
            data['action'].append(8+n+np.arange(len(extra['prior']),dtype=np.int32))
        if key in ('S37','S38'):
            for k in ('packed_grid','geometry','local'):data[k].append(extra[k])
            data['reward'].append(extra['weight'])
        self.v={k:np.concatenate([x.astype(v[0].dtype,copy=False) for x in v]) for k,v in data.items()}
        self.n=len(self.v['action']);self.labels=np.concatenate(table)
        require(0<=self.v['action'].min()<=self.v['action'].max()<len(self.labels) and all(len(v)==self.n for v in self.v.values()),'targets')
        require(np.allclose(self.labels.sum(1),1.,atol=2e-6) and np.isfinite(self.v['reward']).all(),'distribution')
        self.draw=ns['draw'];self.ce=ns['cross_entropy'];self.gpu=None
    def pick(self,rng):
        x=self.draw(rng,self.params,None)
        require(len(x)==96 and x.min()>=0 and x.max()<self.n,'bounds')
        return x
    def loss(self,net,idx):
        if self.gpu is None:self.gpu=torch.from_numpy(self.labels).cuda()
        t=lambda k,dtype:torch.as_tensor(self.v[k][idx],dtype=dtype,device='cuda')
        scores=net(torch.as_tensor(unpack_grid(self.v['packed_grid'][idx]),device='cuda'),t('geometry',torch.long),t('local',torch.float32))
        return self.ce(scores,self.gpu[t('action',torch.long)],t('reward',torch.float32))
    def hashes(self):
        cols={k:sha(memoryview(v)) for k,v in self.v.items() if k!='packed_grid'}
        g=hashlib.sha256()
        for start in range(0,self.n,2048):g.update(memoryview(unpack_grid(self.v['packed_grid'][start:start+2048])))
        cols['grids']=g.hexdigest()
        return dict(columns=cols,table=sha(memoryview(self.labels)),rows=self.n)
def draw_proof(dataset,key):
    rng=np.random.default_rng(95002)
    sites={};prev=0;hits=Counter()
    for b in BUDGETS[key]:
        idx=np.stack([dataset.pick(rng) for _ in range(prev,b)]);prev=b
        if key=='S38':
            for j in ((idx[:,-24:]-dataset.offset)//8).ravel():hits[dataset.parents[j]['task']]+=1
        sites[str(b)]=dict(draws=sha(idx.astype('<i8').tobytes()),rng=fingerprint(rng.bit_generator.state))
    return dict(boundaries=sites,parents=hits)
def precheck(key):
    cpu_only();base=CONTROL/stage_for(key)
    require(read(base/'verified.json')['result']==digest(base/'hist/result.json'),'teacher control')
    data=Student(history_bank('native'),base/'hist',key,e(109)/'side/hist',True)
    result=data.hashes();result.update(draw_proof(data,key))
    reference=e(109)/'runs'/(key+'-hist')
    plan=read(reference/'registration.json')
    for k in ('columns','table','rows'):require(plan[k]==result[k],k)
    for n,actual in result['boundaries'].items():
        r=read(reference/n/'receipt.json')
        require(r['draws']==actual['draws'] and r['parts']['rng']==actual['rng'],'draws '+n)
    require(read(reference/'closed.json')['exposure']==result['parents'],'exposure')
    f=X/'checks/students'/key/(digest(Path(__file__))[:10]+'.json')
    save(f,dict(script=digest(Path(__file__)),protocol=digest(reference/'registration.json'),teacher=digest(base/'hist/result.json'),**result))
    print(key,name(f),result['rows'],len(result['parents']),flush=True)
def register_student(key):
    ancestor=pair_input(selected_parent(key))
    root=LEARN/key
    if key in PREP:
        plan=dict(name=ONLINE_KEYS[key],sites=src(ONLINE_KEYS[key]),ancestor=ancestor,seed=95002,layout=read(LAYOUT/'verified.json')['raw'],dev=[4096])
    else:
        stage=stage_for(key);control=key if key in ('H29','S37','S38') else 'H29'
        plan=dict(seed=95002,ancestor=ancestor,sites=BUDGETS[key],passed=USES[key],dev=[USES[key]],rate=.0001,T=.25,
            transfer='weights-only; new Adam',batch=96,native=read(PACKED/'verified.json')['detail']['native']['file'],
            teacher=read(PAIRS/stage/'verified.json')['result'],proof=digest(X/'checks/students'/control/(digest(Path(__file__))[:10]+'.json')),
            side=read(SIDESET/'verified.json')['result'] if key=='S38' else None)
    print(key,paired_register(root,dict(key=key,**plan),[*STUDENT_CODE,*raw_inputs(),X/'resolved.json']),flush=True)
def teach(key,arm):
    setup();root=LEARN/key
    reg,spec=registered_spec(root)
    parent=selected_parent(key);files=[*raw_inputs(),*packed_parent(parent,arm)]
    if key in PREP:
        files+=layout_files(arm)
        tags=[tag(ONLINE_KEYS[key],c['budget']) for c in spec['sites']]
    else:
        stage=stage_for(key)
        files+=[*data_files(arm,'W1'),*teacher_files(PAIRS/stage,arm)]
        if key=='S38':files.extend([SIDESET/arm/'native-states.npz',SIDESET/arm/'result.json',SIDESET/arm/'done.json',*peer_inputs(SIDESET,['complete'])])
        tags=[tagfit(key,n) for n in spec['sites']]
    opened=own_input(root,arm,[*files,*peer_inputs(root,tags+[k+'-dev' for k in tags])])
    state=source_receipt(parent,arm)
    require(receipt(state[0])==spec['ancestor'],'ancestor')
    if key in PREP:
        maps,b=bundle(LAYOUT,arm)
        require(spec['layout']==b['raw'],'layout')
        results=retry_transfer(root,reg,arm,spec['name'],spec['sites'],state,maps,spec['dev'])
    else:
        native=now_bank(arm,'native')
        base,v=own_teacher(stage,arm)
        require(spec['native']==native.id and spec['teacher']==v['result'],'independent banks')
        if key=='S38':
            h=read(SIDESET/arm/'done.json')
            require(all(h==read(p) for p in peer_inputs(SIDESET,['complete'])) and spec['side']==h['result']==digest(SIDESET/arm/'result.json'),'side')
        data=Student(native,base,key,SIDESET/arm)
        hashes=data.hashes()
        save(root/arm/'bank.json',dict(**hashes,mapping=data.ids,inputs=data.items,offset=data.offset,width=data.width))
        l=Fitting(state[1]['net']);before=state[0]['semantic'];results={};hits=Counter()
        for n in spec['sites']:
            title=tagfit(key,n)
            m,s,tape,stats=advance_fit(data,root/arm,title,key,reg,before,l,n,stop=root/'STOP')
            wait_peer(root,arm,title,receipt(m));before=m['semantic']
            if key=='S38':
                for r in tape.splitlines():
                    for i in json.loads(r)['indices'][-24:]:
                        require(i>=data.offset,'missing side data')
                        hits[data.parents[(i-data.offset)//8]['task']]+=1
            r=dict(key=before,stats=stats,exposures=dict(hits))
            if n in spec['dev']:r['dev']=assess(root,arm,title,l)
            require(fingerprint(l.state())==fingerprint(s),'unchanged')
            results[title]=r
        if key=='S38':require(sum(hits.values())==24*l.step,'side draws')
    save(root/arm/'read-set.json',sorted(opened))
    save(root/arm/'done.json',dict(key=key,protocol=reg,outcomes=results))
if __name__=='__main__':
    key,mode=sys.argv[1:3]
    if mode=='control':precheck(key)
    elif mode=='run':
        for k in key.split(','):
            register_student(k)
            run_pair(Path(__file__),LEARN/k,[k])
    else:teach(key,mode)
