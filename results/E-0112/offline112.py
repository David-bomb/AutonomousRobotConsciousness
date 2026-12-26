"""Versioned offline steps. Complete optimizer, queue, sampler and supervision logs."""
from replay112 import *
import hashlib
from collections import OrderedDict
BASELINE_CODE=PKG+[Path(__file__),V/'elite_initializer.py',F/'achieved_elite.py']
OFF=dict(np=np,F=torch.nn.functional,BATCH=96,blake2b=hashlib.blake2b)
registered('elite_initializer.py','draw objective',OFF)
OFF['base_draw']=OFF['draw']
registered('achieved_elite.py','draw_mixed',OFF)
W_BUDGET=[128,512,2048,8192]
A_BUDGET=[12288,16384,24576]
class Samples:
    def __init__(self,root,kind,proof):
        home=root/kind;spec=read(home/'bank.json')
        require(proof['file']==digest(home/'bank.json') and spec['key']==kind,'manifest changed')
        self.spec=spec
        self.id=proof['file']
        self.n=spec['states']
        self.goal=kind=='goal'
        self.names=spec['ordered']
        self.gather(home)
    def gather(self,home):
        layout=self.names;size=self.n
        require([v[0] for v in layout]==sorted({v[0] for v in layout}) and size>0,'layout')
        family={}
        for i,(_,par,f) in enumerate(layout):
            if self.goal:family.setdefault(f,{}).setdefault(par,[]).append(i)
            else:family.setdefault(f,[]).append(i)
        self.options=[([v[p] for p in sorted(v)] if self.goal else v) for _,v in sorted(family.items())]
        values={};idx=np.empty(size,dtype=np.int32);pos=0;key='task' if self.goal else 'parent'
        for i,rec in enumerate(self.spec['shards']):
            p=home/f'{i:03}.npz'
            require(digest(p)==rec['file'],'changed data shard')
            finish=pos+rec['states']
            with np.load(p,allow_pickle=False) as z:
                idx[pos:finish]=z[key].astype(np.int32)*8+z['orientation']
                for name_ in z.files:
                    if name_ in (key,'orientation'):continue
                    a=z[name_];k=name_
                    if k=='grids':a=compact(a);k='packed_grid'
                    if k not in values:values[k]=np.empty((size,*a.shape[1:]),dtype=a.dtype)
                    values[k][pos:finish]=a
            pos=finish
        edges=np.flatnonzero(np.r_[True,idx[1:]!=idx[:-1],True])
        require(size==pos and np.array_equal(idx[edges[:-1]],np.arange(8*len(layout))) and
            np.all(np.ptp(np.diff(edges).reshape(-1,8),axis=1)==0),'layout verification')
        self.edge=edges;self.v=values
    def extract(self,idx):
        out={k:v[idx] for k,v in self.v.items()}
        out['grids']=unpack_grid(out.pop('packed_grid'))
        return out
class Batch:
    def __init__(self,native,extra=None):
        self.native=native
        self.extra=extra
        self.n=native.n
        self.items=[native.id,extra.id if extra else None]
    def pick(self,rng):
        b=self.native
        if self.extra is None:return OFF['draw'](rng,b.options,b.edge)
        return OFF['draw_mixed'](rng,b.options,b.edge,b.n,self.extra.options,self.extra.edge)
    def loss(self,net,idx):
        if self.extra is None:
            data=self.native.extract(idx)
        else:
            require((idx[:48]<self.n).all() and (idx[48:]>=self.n).all(),'mix order')
            x=self.native.extract(idx[:48]);y=self.extra.extract(idx[48:]-self.n)
            data={k:np.concatenate((x[k],y[k])) for k in x}
        tensor=lambda k,dt:torch.as_tensor(data[k],dtype=dt,device='cuda')
        scores=net(tensor('grids',torch.uint8),tensor('geometry',torch.long),tensor('local',torch.float32))
        return OFF['objective'](scores,tensor('action',torch.long),tensor('reward',torch.float32))
def fileset(root,kind):
    return [root/kind/'bank.json',*sorted((root/kind).glob('*.npz'))]
def history_bank(kind):
    data=read(OLD/'verified.json')
    require(data['registration']==digest(OLD/'registration.json') and data[kind]['original_check'],'old bank')
    return Samples(OLD,kind,data[kind])
def now_bank(arm,kind):
    x,d=bundle(PACKED,arm)
    require(not x[kind]['original_check'] and x['visited']==x['quartets']==960,'new bank')
    return Samples(PACKED/arm,kind,x[kind])
def unpack_controls(root):
    p=root/'selected.z'
    vals=read(root/'verified.json') if root==OLD else read(root/'done.json')['detail']
    require(digest(p)==vals['data'],'examples')
    return json.loads(zlib.decompress(p.read_bytes()))
class Fitting:
    def __init__(self,weights,seed=95002,rate=.0001):
        setup(seed)
        self.net=Navigator().cuda()
        if weights is not None:self.net.load_state_dict(weights)
        self.optim=torch.optim.Adam(self.net.parameters(),lr=rate)
        self.rng=np.random.default_rng(seed)
        self.step=0;self.total=0.;self.draws=0;self.nonzero=0
        self.net.train()
    def state(self):
        return dict(net=tensor_tree(self.net.state_dict()),adam=tensor_tree(self.optim.state_dict()),
            rng=globals_rng(),history=dict(total=self.total,nonzero=self.nonzero),
            counters=dict(updates=self.step,draws=self.draws),
            queue=dict(i=self.step,pcg=copy.deepcopy(self.rng.bit_generator.state)))
    def restore(self,st):
        require(st['queue']['i']==st['counters']['updates'],'cursor')
        self.net.load_state_dict(st['net'],strict=True);self.optim.load_state_dict(st['adam'])
        self.step=st['queue']['i'];self.draws=st['counters']['draws']
        self.rng.bit_generator.state=st['queue']['pcg'];apply_rng(st['rng'])
        self.total=st['history']['total'];self.nonzero=st['history']['nonzero']
        require(fingerprint(self.state())==fingerprint(st),'offline reload')
    def step_once(self,data):
        idx=data.pick(self.rng)
        loss=data.loss(self.net,idx)
        self.optim.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.net.parameters(),1.,error_if_nonfinite=True)
        self.optim.step();val=float(loss.detach());g=float(norm)
        self.nonzero+=int(g!=0.);self.step+=1;self.total+=val;self.draws+=len(idx)
        return dict(step=self.step,indices=idx.tolist(),loss=val,norm=g)
def verify_off(st):
    require(st['queue']['i']==st['counters']['updates'],'position')
    n=st['queue']['i']
    if n:require(st['adam']['state'] and all(int(v['step'])==n for v in st['adam']['state'].values()),'Adam steps')
def advance_fit(d,root,title,stage,reg,parent,l,budget,seed=95002,stop=None):
    before=l.state();verify_off(before)
    t=dict(registration=reg,branch=title,unit='updates',codec='zlib',budget=budget,start_step=l.step,
           parent=parent,initial=fingerprint(before),seed=seed,inputs=d.items,stage=stage)
    folder=root/title;save(folder/'contract.json',t)
    res=obtain(folder,t,False)
    if res is None:
        started=time.monotonic();train=[];first={};hooks=first_updates(l,first)
        while l.step<budget:
            if l.step%128==0:
                require_strict(torch)
                if stop:require(not stop.exists(),'stop')
            row=l.step_once(d)
            train.append(row)
            if len(train)==1:
                for hook in hooks:hook.remove()
            if l.step%2048==0:print(utc(),root.name,title,l.step,round(l.total/l.step,7),round(time.monotonic()-started,1),flush=True)
        active=l.state();verify_off(active)
        for v in l.optim.state.values():require(v['exp_avg'].is_cuda and v['exp_avg_sq'].is_cuda,'CUDA moments')
        require(sum(len(r['indices']) for r in train)==l.draws-before['counters']['draws'],'exposures')
        info=dict(probe=first,loss=l.total/l.step,nonzero=sum(r['norm']!=0 for r in train),
                  draws=l.draws,draw_hash=sha(np.asarray([r['indices'] for r in train],dtype='<i8').tobytes()),
                  loss_hash=sha(np.asarray([r['loss'] for r in train],dtype='<f8').tobytes()))
        res=commit(folder,t,active,tape_text(train),info)
    else:
        verify_off(res[1]);l.restore(res[1])
    require(fingerprint(res[1])==fingerprint(l.state()),'live optimizer')
    return res
def same_as_107(st):
    g=st['rng'];n=g['numpy']
    return dict(net=OrderedDict(st['net']),adam=st['adam'],rng=st['queue']['pcg'],step=st['queue']['i'],sum_loss=st['history']['total'],
        global_rng=dict(python=g['python'],numpy=(n[0],n[1].tolist(),*n[2:]),cpu=g['cpu'],cuda=g['gpu']))
def control(mode):
    setup()
    root=X/'checks/offline'/digest(Path(__file__))[:10]
    spec=dict(seed=95002,origin='D25 historic',bank=digest(OLD/'native/bank.json'),code=seal_code(BASELINE_CODE),device=profile(torch))
    reg=save(root/'registration.json',spec)
    l=Fitting(archival('D25'));d=Batch(history_bank('native'))
    prev=initial_weights(l.net.state_dict());prior=None
    for budget in (128,512):
        title=str(budget)
        if budget==128 and mode=='restart':
            t=read(root/'live'/title/'contract.json')
            require(t['parent']==prev and t['initial']==fingerprint(l.state()) and t['registration']==reg and t['budget']==128 and t['inputs']==d.items,'initial')
            m,state,tape,aux=obtain(root/'live'/title,t);verify_off(state);l.restore(state)
            for k,v in [('parent','different'),('budget',512),('start_step',128)]:
                try:obtain(root/'live'/title,dict(t,**{k:v}))
                except ValueError:pass
                else:raise ValueError('bad identity')
        else:m,state,tape,aux=advance_fit(d,root/mode,title,'control',reg,prev,l,budget)
        expected=read(e(107)/'W-checked.json')['branches']['W-old']['budgets'][title]
        parts={k:fingerprint(v) for k,v in same_as_107(state).items()}
        print(mode,budget,aux['loss'],{k:v==expected['parts'][k] for k,v in parts.items()},flush=True)
        require(parts==expected['parts'],'offline state')
        prior=tape if prior is None else prior+tape
        sequence=[json.loads(line) for line in prior.splitlines()]
        require(sha(np.array([r['indices'] for r in sequence],dtype='<i8').tobytes())==expected['draws'],'samples')
        frames=sorted((e(107)/'runs/W-old/generations').iterdir())[1:1+budget//128]
        losses=b''.join((f/'loss.bin').read_bytes() for f in frames)
        require(np.asarray([r['loss'] for r in sequence],dtype='<f8').tobytes()==losses,'loss history')
        if budget==512 and mode=='restart':
            want=obtain(root/'live'/title,m['identity'])[0]
            require(receipt(want)==receipt(m),'continuation')
            save(root/'verified.json',dict(steps=budget,draws=l.draws,parts=parts,interruption=128,key=m['semantic'],rejected=3))
        prev=m['semantic']
if __name__=='__main__':control(sys.argv[1])
