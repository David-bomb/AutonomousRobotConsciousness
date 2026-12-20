"""Rebuild public, train-only observations from the archived action prefixes. No policy sampling."""
from fit110 import *
ROOT=Z/'panels'
def bank(tag):
    return {'A47':'head-bank46','S47':'train47','W48':'post48/0','U46':'twotapes48','E50':'post176/eachnativefull','T46':'turn-start-bank'}[tag]
def data(tag):
    loc=F/bank(tag)
    rec=read(loc/'result.json')
    if tag in ('A47','U46'):
        p=loc/('data.npz' if tag=='A47' else 'views.npz')
        with np.load(filesame(p,rec['data']),allow_pickle=False) as z:
            return {k:z[k]for k in z.files}
    chunks=[]
    for f,h in sorted(rec.get('features',rec['files']).items()):
        if not f.endswith('.npz'):continue
        with np.load(filesame(loc/f,h),allow_pickle=False) as z:chunks.append({k:z[k]for k in z.files if z[k].ndim})
    check(len(chunks)==48,tag)
    return {k:np.concatenate([x[k] for x in chunks])for k in chunks[0]}
def rows_of(tag):
    if tag=='U46':return [r for g in read(oldfile(F/'service-skills-v1/train.json')).values()for r in g]
    return read(oldfile(V))['native']
def build(e,tag):
    folder=ROOT/tag
    loc=F/bank(tag)
    rows=rows_of(tag)
    check(all('train' in r['name'] for r in rows),'split')
    z=data(tag)
    n=len(z['head'])
    if tag=='T46':
        tr=functions(e,'rotation_probe','transformed').transformed
        z.update(index=np.arange(n)//8,step=np.zeros(n,dtype=int))
    else:check(n==len(z['action']) and np.array_equal(np.unique(z['index']),np.arange(960)) if tag!='U46' else len(rows)==1000,tag)
    count=0
    ends=0
    store=[]
    hashes=[]
    for j in range(n):
        pos=int(z['index'][j])
        step=int(z['step'][j])
        if not step:
            if tag=='T46':row=tr(rows[pos],j%4,(j//4)%2==1)
            else:row=rows[pos]
            ride=e.course.CourseRide(row)
            start=j
            count+=1
        check(j-start==step and pos==z['index'][start],(tag,j))
        v=e.encode(ride.view())
        check(np.array_equal(v[2],z['head'][j,544:]),(tag,j,'local'))
        store.append(v)
        if tag!='T46':
            _,done=ride.step(int(z['action'][j]))
            if done:
                ends+=1
                check(j+1==n or z['step'][j+1]==0,(tag,j,'early end'))
                rec=ride.record()
                if tag=='U46':check(rec['success'] and abs(rec['actual_return']-float(z['reward'][j]))<1e-6,(tag,j,'reward'))
                else:check(bool(rec['success'])==bool(z['won'][j]),(tag,j,'won'))
        if len(store)==1024 or j==n-1:
            grids,geometry,local=e.batch(store,'cpu')
            mem=io.BytesIO()
            np.savez_compressed(mem,g=grids.numpy(),p=geometry.numpy(),l=local.numpy())
            hashes.append(obj(folder/(str(len(hashes))+'.npz'),mem.getvalue()))
            store=[]
    meta=dict(tag=tag,rows=n,prefixes=count,ends=ends,source=digest(oldfile(loc/'result.json')),code=digest(Z/'views110.py'),sha=hashes,local=sha(z['head'][:,544:].tobytes()))
    bind(folder/'receipt.json',meta)
    print(tag,n,count,ends,flush=True)
def features(e,tag,a,p,z):
    t=e.torch
    folder=ROOT/tag
    r=read(folder/'receipt.json')
    check(r['code']==digest(Z/'views110.py') and r['source']==digest(oldfile(F/bank(tag)/'result.json')) and r['local']==sha(z['head'][:,544:].tobytes()),tag)
    trunk={k:v for k,v in frozen(p)['state'].items() if k.startswith('layers.')}
    base=frozen(donor('R40',a))['state']
    check(all(t.equal(base[k],v) for k,v in trunk.items()),'frozen trunk')
    path=folder/(a+'.pt')
    receipt=folder/(a+'.json')
    if not receipt.exists():
        device='cuda'
        net=model(e,p,device)
        captured=[]
        hook=net.head[0].register_forward_pre_hook(lambda module,x:captured.append(x[0].detach().cpu()))
        with t.no_grad():
            for j,h in enumerate(r['sha']):
                with np.load(filesame(folder/(str(j)+'.npz'),h))as arr:
                    args=[t.from_numpy(arr[k]).to(device)for k in ['g','p','l']]
                for lo in range(0,len(args[0]),64):net(*(x[lo:lo+64]for x in args))
        hook.remove()
        x=t.cat(captured)
        original=t.from_numpy(z['head'])
        check(t.equal(x[:,544:],original[:,544:]),'prefix')
        delta=float((x-original).abs().max())
        if a=='hist':
            check(t.allclose(x,original,atol=2e-5,rtol=1e-5),(tag,delta))
            x=original
        require_strict(t)
        if not path.exists():put(path,encode(x))
        check(t.equal(frozen(path),x),'feature digest')
        bind(receipt,dict(code=r['code'],input=digest(folder/'receipt.json'),arm=a,tag=tag,features=record(x),trunk=fingerprint(trunk),sha=digest(path),
             max_abs=delta,source='historical CPU after CUDA check' if a=='hist' else 'corresponding strict CUDA CNN'))
    m=read(receipt)
    check(m['trunk']==fingerprint(trunk) and m['input']==digest(folder/'receipt.json'),'source')
    return frozen(filesame(path,m['sha'])),m
if __name__=='__main__':
    e=runtime(setup())
    for k in sys.argv[1:]:
        if not (ROOT/k/'receipt.json').exists():build(e,k)
