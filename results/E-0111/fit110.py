from online110 import *
from functools import lru_cache
import hashlib
def functions(e,file,names,extra=None):
    ns=dict(torch=e.torch,np=np,SEED=SEED,random=random,Counter=Counter,defaultdict=defaultdict,course=e.course,
        read=read,digest=digest,FOLDER=V.parent,Navigator=e.model,encode=e.encode,batch=e.batch,HERE=F)
    ns.update(extra or {})
    extract(source(file+'.py'),names.split(),ns)
    return SimpleNamespace(**ns)
def model(e,path,device='cuda'):
    m=e.model()
    m.load_state_dict(frozen(path)['state'])
    return m.to(device).eval().requires_grad_(False)
def record(t):
    return fingerprint(t.detach().cpu().contiguous())
def grad(torch,optim,loss,parameters,mask=None):
    optim.zero_grad(set_to_none=True)
    loss.backward()
    if mask:mask()
    norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
    optim.step()
    return float(loss.detach()),float(norm)
def verify(folder,reg,prev,b):
    key=(folder/'COMMIT').read_text()
    h=read(filesame(folder/'receipt.json',key))
    check((h['registration'],h['previous'],h['budget'])==(reg,prev,b),'Generation')
    for f,v in h['files'].items():filesame(folder/f,v)
    st=frozen(folder/'state.pt')
    check({n:fingerprint(t) for n,t in st.items()}==h['parts'] and st['step']==b,'State')
    check(all(int(v['step'])==b for v in st['adam'].get('state',{}).values()),'Count')
    return key,st
def fit(e,k,a,factory):
    t=e.torch
    label=k+'-'+a
    home=BR/label
    points=thresholds(k)
    parents={p:donor(p,a) for p in [W[k]['parent']]+{'E50':['U46'],'S47':['R46'],'N49':['R48']}.get(k,[])}
    primary=parents[W[k]['parent']]
    check(seed(k)==SEED and read(oldfile(register(k)))['seed']==SEED,'seed')
    s=setup(True)
    ctx=factory(e,k,a,primary,parents)
    require_strict(t)
    meta=dict(tag=k,label=label,arm=a,profile=profile(t),thresholds=points,seed=SEED,parents={p:dict(file=name(f),sha=digest(f)) for p,f in parents.items()},
        archive=digest(SEAL),history=digest(Z/'history.json'),original=W[k]['reference_sha'],source={p:digest((X if (X/p).is_file() else Z)/p) for p in sorted(set(['online110.py','safe110.py','fit110.py',Path(sys.argv[0]).name]+getattr(ctx,'sources',[])))},
        data=ctx.data,policy='E-0111, see plan.json. Fresh Adam per fit, no selection on dev.',e111=code111('train111.py'),preflight=digest(seal111))
    registration=bind(home/'registration.json',meta)
    prev=registration
    start=0
    draws=[]
    metrics=[]
    results={}
    rng=getattr(ctx,'rng',None)
    for b in points:
        folder=home/str(b)
        for i in range(start,b):
            idx,loss,norm=ctx.step(i)
            check(math.isfinite(loss) and math.isfinite(norm),label)
            draws.append(np.asarray(idx,dtype='<i8').reshape(-1))
            metrics.append((loss,norm))
        start=b
        require_strict(t)
        net=ctx.materialize()
        check(next(net.parameters()).is_cuda and all(t.isfinite(x).all() for x in net.parameters()),label)
        adam=ctx.optim.state_dict() if ctx.optim else {}
        if b:check(len(adam['state']) and all(v['exp_avg'].is_cuda and t.isfinite(v['exp_avg_sq']).all() for v in adam['state'].values()),'Adam')
        state=dict(step=b,net=net.state_dict(),adam=adam,learned=ctx.learned() if hasattr(ctx,'learned') else {},rng=dict(python=random.getstate(),cpu=t.get_rng_state(),cuda=t.cuda.get_rng_state(),sampler=rng.bit_generator.state if rng is not None else None))
        raw=np.concatenate(draws).tobytes() if draws else b''
        track=np.array(metrics,dtype='<f8')
        files={'draws.bin':obj(folder/'draws.bin',raw),'metrics.bin':obj(folder/'metrics.bin',track.tobytes())}
        parts={n:fingerprint(v) for n,v in state.items()}
        if not (folder/'state.pt').exists():put(folder/'state.pt',encode(state))
        files['state.pt']=digest(folder/'state.pt')
        h=dict(registration=registration,previous=prev,budget=b,parts=parts,files=files,examples=len(raw)//8)
        check({n:fingerprint(v)for n,v in frozen(folder/'state.pt').items()}==parts,'Rerun mismatch')
        key=bind(folder/'receipt.json',h)
        obj(folder/'COMMIT',key.encode())
        prev,st=verify(folder,registration,prev,b)
        check(key==prev and all(t.equal(v.cpu(),st['net'][n]) for n,v in net.state_dict().items()),'State')
        out=dev(t,e.course,net,label,b,folder,key,dict(updates=b,examples=h['examples']))
        old=frozen(oldfile(orig(k,b)/'weights.pt'))['state']
        diff={n:float((v.cpu()-old[n]).abs().max())for n,v in net.state_dict().items()}
        results[b]=dict(key=key,parts=parts,files=files,examples=h['examples'],loss=float(track[:,0].mean()) if b else None,
            positive=int((track[:,1]>0).sum()) if b else 0,max_abs=max(diff.values()),historical=read(orig(k,b)/'summary.json')['dev'],**out)
        print(label,b,out['dev'],results[b]['loss'],max(diff.values()),flush=True)
    bind(home/'closed.json',dict(key=prev,registration=registration,points=results))
def main(factory):
    e=runtime(setup(True))
    for k in sys.argv[1:]:
        for a in ARMS:
            if (BR/(k+'-'+a)/'closed.json').exists():continue
            fit(e,k,a,factory)
