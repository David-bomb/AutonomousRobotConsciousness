"""Recreate L38 D43 W44 W45 supervised stages. Parent-specific features, labels and all draw records."""
from latebase112 import *
import hashlib
FIT_CODE=BASECODE+[Path(__file__),X/'offline112.py',X/'stream112.py']
def prep_api():
    c=dict(original=SimpleNamespace(BATCH=96),np=np)
    registered('iterated_native.py','sample',c)
    d=dict(torch=torch,np=np,base=SimpleNamespace(**c),blake2b=hashlib.blake2b)
    registered('service_leaf_training.py','inputs draw loss',d)
    e=dict(np=np);registered('service_window_training.py','draw',e)
    d['window']=e['draw']
    f=dict(torch=torch,F=torch.nn.functional)
    registered('diagonal_projection.py','extract objective',f)
    g=dict(torch=torch);registered('service_window_returns.py','objective target',g)
    return SimpleNamespace(**d,diagonal=SimpleNamespace(**f),margin=SimpleNamespace(**g))
class Packed:
    def __init__(self,x):self.x=x
    def __getitem__(self,z):return unpack_grid(self.x[z])
def read_bends(arm):
    if arm=='hist':
        root=bend_root(True);directory=root/'hist';seal=read(root/'verified.json')
        require(seal['registration']==digest(root/'registration.json') and seal['data']==digest(directory/'data.z'),'bends')
        return json.loads(zlib.decompress((directory/'data.z').read_bytes())),directory
    return bundle(BENDS,arm)[0],BENDS/arm
def turn_files(arm,role):
    paths=layout_files(arm,BENDS)
    meta=bundle(BENDS,arm)[0]
    return paths+[BENDS/arm/role/spec['file'] for spec in meta['blocks'][role]]
def unpack_turns(meta,directory,role):
    raw={};index=0
    bounds=np.r_[0,np.cumsum(np.repeat([meta[role][t]['steps'] for t in meta['ids']],8))]
    total=int(bounds[-1])
    for part in meta['blocks'][role]:
        f=directory/role/part['file'];require(part['sha']==digest(f) and part['offset']==index,'shard')
        with np.load(f,allow_pickle=False) as arrays:
            for field in arrays.files:
                v=arrays[field]
                if not index:raw[field]=np.empty((total,*v.shape[1:]),dtype=v.dtype)
                require(len(v)==part['n'] and v.dtype==raw[field].dtype,'states')
                raw[field][index:index+len(v)]=v
        index+=part['n']
    raw['grids']=Packed(raw.pop('packed_grid'));require(total==index,'lengths')
    return raw,bounds
def subset(meta,tag):
    fam=defaultdict(list);times=dict(visible={},choice={},first={})
    for i,(t,f) in enumerate(zip(meta['ids'],meta['families'],strict=True)):
        if tag=='W44':
            v=meta['visible'][t]
            targets=sorted(int(j) for j,d in v.items() if d['choice'] and not d['center'])
            if not targets:continue
            times['visible'][i]=np.array(sorted(map(int,v)))
            times['choice'][i]=np.array(targets);times['first'][i]=np.array(targets[:1])
        fam[f].append(i)
    require(len(fam)==10,'families')
    return [v for k,v in sorted(fam.items())],(times if tag=='W44' else np.full(len(meta['ids']),-1,np.int32))
def hist_margin():
    b=X/'checks/margin'/digest(Path(mx.__file__))[:10];proof=read(b/'verified.json')
    require(proof['data']==digest(b/'data.z') and proof['registration']==digest(b/'registration.json'),'margin')
    return json.loads(zlib.decompress((b/'data.z').read_bytes())),proof
class LateBank:
    def __init__(self,tag,parent,material,strict_parent=True):
        self.api=prep_api();self.tag=tag;self.items=dict(stage=tag,actor=initial_weights(parent))
        self.teacher=None
        if tag=='W45':
            self.prepare_margin(parent,*material,strict_parent)
            return
        meta,directory=material
        role='raw' if tag=='L38' else 'diagonal'
        self.items.update(material=sha(pack(meta)),role=role,ids=len(meta['ids']))
        self.raw,self.bounds=unpack_turns(meta,directory,role)
        self.opts=subset(meta,tag);self.leaf=np.asarray(meta['leaf'],dtype=np.int64)
        if tag=='D43':
            self.diagonal(parent);return
        self.teacher=act.cuda_policy(parent)
        self.items.update(leaves=len(self.leaf),choice=len(meta['ids']) if tag=='L38' else len(self.opts[1]['first']))
    @torch.no_grad()
    def prepare_margin(self,parent,material,rows,strict_parent):
        chosen=[];actions=[];rewards=[];obs=[];first={}
        for i,event in enumerate(material['events']):
            t=event['id'];row=rows[t];sim=course.CourseRide(row)
            for c in event['prefix']:require(not sim.step(int(c))[1],'prefix')
            obs.append(observation(sim.view()));actions.append(event['action']);rewards.append(event['values'])
            if 'first' in event['labels']:first[t]=i
        self.opts=np.asarray([first[t] for t in sorted(first)],dtype=np.int64)
        teacher=act.cpu_policy(parent)
        q=torch.cat([teacher(*batch(obs[j:j+32],'cpu')) for j in range(0,len(obs),32)])
        a=q.argmax(1);mismatch=(a!=torch.tensor(actions));n=int(mismatch.sum())
        if strict_parent:require(n==0,'R44 labels')
        self.raw={n:v.numpy() for n,v in zip(('grids','geometry','local'),batch(obs,'cpu'),strict=True)}
        self.targets=self.api.margin.target(q,torch.tensor(rewards,dtype=q.dtype),8).cuda()
        self.items.update(rows=len(obs),first=len(first),mismatch=n,mismatch_first=int(mismatch[self.opts].sum()),
            data=sha(pack(material['events'])),target=fingerprint(self.targets),scores=fingerprint(q),strict_parent=strict_parent)
    @torch.no_grad()
    def diagonal(self,parent):
        teacher=act.cuda_policy(parent)
        n=int(self.bounds[-1])
        h=torch.empty((n,128),device='cuda')
        for j in range(0,n,96):
            idx=np.arange(j,min(j+96,n))
            x,q=self.api.diagonal.extract(teacher,self.api.inputs(self.raw,idx,'cuda'))
            if j%9600==0 or j+96>=n:require(torch.equal(teacher.head[2](x),q),'cache')
            h[j:j+len(idx)]=x
        self.prepared=(h,torch.as_tensor(self.raw['action'],device='cuda',dtype=torch.long),torch.as_tensor(self.raw['reward'],device='cuda',dtype=torch.float32))
        self.items.update(rows=n,features=fingerprint(h))
        del self.raw
    def pick(self,rng):
        if self.tag=='L38':return self.api.draw(rng,self.opts,self.bounds,self.leaf,16)
        if self.tag=='W44':return self.api.window(rng,self.opts,self.bounds,'first')
        if self.tag=='W45':return rng.choice(self.opts,96)
        return self.api.base.sample(rng,self.opts,self.bounds)
    def loss(self,net,u):
        if self.tag=='D43':
            idx=torch.as_tensor(u,dtype=torch.long,device='cuda')
            h,actions,rewards=(v[idx] for v in self.prepared)
            return self.api.diagonal.objective(net.head[2](h),actions,rewards,'four')
        q=net(*self.api.inputs(self.raw,u,'cuda'))
        if self.tag=='W45':
            return self.api.margin.objective(q,self.targets[torch.as_tensor(u,dtype=torch.long,device='cuda')])
        with torch.no_grad():
            soft=(self.teacher(*self.api.inputs(self.raw,u[:80],'cuda'))/.25).softmax(1)
            acts=torch.as_tensor(self.raw['action'][u],dtype=torch.long,device='cuda')
            r=torch.as_tensor(self.raw['reward'][u],dtype=torch.float32,device='cuda')
        return self.api.loss(q,soft,acts,r)
def early_prep(root,arm,k,key,origin,mat,rule,strict_parent=True,seed=None):
    weights=origin[1]['net'];m=origin[0];prior=m['semantic']
    seed=rule['seed'] if seed is None else seed
    l=Fitting(weights,seed);cols=cols_for(k);limit_model(l.net,cols)
    if k=='D43':l.optim=torch.optim.Adam(l.net.head[2].parameters(),lr=.001)
    d=LateBank(k,weights,mat,strict_parent)
    save(root/arm/(k+'-inputs.json'),d.items)
    results={};draws=[];metrics=[]
    for b in rule['thresholds']:
        token=k+'-'+str(b)
        res=advance_fit(d,root/arm,token,k,key,prior,l,b,seed,root/'STOP')
        m,st,tape,details=res
        if arm!='hist':wait_peer(root,arm,token,receipt(m))
        prior=m['semantic']
        for line in tape.splitlines():
            r=json.loads(line);draws+=r['indices'];metrics.append((r['loss'],r['norm']))
        require(len(draws)==96*b,'draws')
        results[str(b)]=dict(proof=receipt(m),end=m['end'],delta=check_delta(weights,st['net'],cols),
            nonzero=details['nonzero'],loss=details['loss'],draws=sha(np.asarray(draws,dtype='<i8').tobytes()),
            metrics=sha(np.asarray(metrics,dtype='<f8').tobytes()))
    return res,results
def training_control(k):
    setup();spec=schedule()[k];donor=history_parent(PREV[k])
    root=X/'checks/late-fit'/digest(Path(__file__))[:10]/k
    if k=='W45':
        source,info=hist_margin()
        mat=(source,native_input(read(CASES)['native']))
        prior=info['data']
    else:
        mat=read_bends('hist')
        prior=sha(pack(mat[0]))
    key=pin(root,dict(stage=k,rule=spec,control=True,archive=digest(A/'seal.json'),device=profile(torch),prior=prior,parent=donor[0]),
            FIT_CODE+plan_input()+[history_config(k)])
    res,track=early_prep(root,'hist',k,key,donor,mat,spec)
    points={}
    for b in spec['thresholds']:
        step=str(b);d=root/'hist'/(k+'-'+step);output=obtain(d,read(d/'contract.json'))
        ref=hpoint(k,b)
        points[step]=check_history(k,output,track[step]['draws'])
        points[step]['metrics']=ref['files']['metrics.bin']==track[step]['metrics']
        require(points[step]['metrics'],'metrics')
    save(root/'verified.json',dict(registration=key,points=points,track=track));print(name(root),'exact',spec['thresholds'],flush=True)
if __name__=='__main__':
    for k in sys.argv[1].split(','):training_control(k)
