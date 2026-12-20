"""M-01. Exact historical W48 as local control only. Strict CUDA, instrument all 16 Adam steps."""
from history112 import *
import struct
M=X/'numeric'
def arr(q):return q.detach().cpu().contiguous().tolist()
def get_W48():
    nodes=read(X/'dependencies.json')['main'];p=D/nodes['W48']['path']
    require(digest(p)==nodes['W48']['weight'],'W48')
    net=Navigator()
    net.load_state_dict(torch.load(p,weights_only=True,map_location='cpu')['state'])
    return net.requires_grad_(False).eval().cuda()
def historical():
    seal=verify_archive()
    r=read(F/'turntune48/registration.json')
    frozen=e(110)/'archive-v1/registered'
    used=[frozen/'service_turntune48.py',frozen/'service_post48.py',frozen/'service_radial47.py',frozen/'service_compact48.py',
          F/'turntune48/registration.json',F/'wake48/all7/0/weights.pt',F/'turntune48/eachnativefull/16/weights.pt',
          F/'turntune48/eachnativefull/16/fit.json', F/'post48/0/result.json',F/'post48/0/returns.npy']
    root=F/'post48/0'
    info=read(root/'result.json')
    used.extend(root/f for f in info['files'])
    version=X/'archive-versions'
    require(digest(version/'manifest.json')==read(version/'seal.json')['manifest'],'versions')
    old=read(version/'manifest.json')
    require(all(old[name(p)]==digest(p) for p in used),'M01 inputs')
    require(r['weights']==digest(used[5]) and r['driver']==digest(used[0]),'registration')
    for p in used[1:4]:require(r['code'][p.name]==digest(p),p.name)
    ns=dict(torch=torch,np=np,digest=digest,TEMP=.025,T=.025,ARMS=r['arms'],UNITS=r['units'])
    extract(used[1],['merged'],ns)
    extract(used[2],['score'],ns)
    extract(used[0],['predict','loss','write'],ns)
    z=ns['merged'](root,info['files'])
    net=get_W48();units=r['units']
    x=torch.from_numpy(z['head']).cuda()
    i,a,step=[torch.from_numpy(z[k]).cuda() for k in ('index','action','step')]
    v=torch.tensor(np.load(root/'returns.npy',allow_pickle=False),device='cuda')
    b=torch.where(step==0)[0][i]
    values=dict(x=x,q=net.head(x),h=net.head[0](x)[:,units],w=net.head[2].weight[:,units].T,prev=x[:,615:623],a=a,b=b,reward=(v,))
    hist=torch.tensor(read(used[7])['coefficients'],device='cuda')
    template=torch.load(used[6],map_location='cpu',weights_only=True)['state']
    manual=get_W48();ns['write'](manual,hist)
    require(initial_weights(manual.state_dict())==initial_weights(template),'archival coefficient write')
    return ns,values,hist,net,r,dict(used=seal_code(used),rows=len(x),registered=read(used[7])['loss'],driver=r['driver'])
def cast(z,dt):
    return {k:(v.to(dt) if torch.is_tensor(v) and v.is_floating_point() else (v[0].to(dt),) if k=='reward' else v) for k,v in z.items()}
def diagnostics(ns,z,theta):
    q=ns['predict'](z,theta);a=q.topk(2).values
    return dict(q=q,arg=q.argmax(1),margin=a[:,0]-a[:,1])
def variant(mode,ns,z,hist,net,r):
    dt=torch.float64 if mode in ('double','full64') else torch.float32
    z=cast(z,dt);units=r['units'];theta=torch.zeros(7,8,device='cuda',dtype=dt,requires_grad=True)
    if mode=='full64':
        m=get_W48().double();z['h']=m.head[0](z['x'])[:,units];z['q']=m.head(z['x'])
    if mode=='copy':
        z={k:v.contiguous() if torch.is_tensor(v) else v for k,v in z.items()}
    if mode=='mv':
        # Isolate summation order. Same scores, single matrix per training trip.
        m=get_W48();x=z['x']
        z['h']=torch.cat([m.head[0](v)[:,units] for v in x.split(128)])
        z['q']=torch.cat([m.head(v) for v in x.split(128)])
    def loss(p):
        if mode not in ('local64','local32','reverse','floatprefix'):return ns['loss']([z],p,'eachnativefull')
        q=ns['predict'](z,p);logs=(q/.025).log_softmax(1)
        selected=logs.gather(1,z['a'][:,None])[:,0]
        if mode in ('local64','local32'):
            dt1=torch.float64 if mode=='local64' else torch.float32
            total=selected[index].cumsum(1,dtype=dt1)
            prefix=torch.where(offset==0,0.,total[group,(offset-1).clamp(min=0)]).exp()
        else:
            ct=selected.cumsum(0,dtype=torch.float64 if mode=='reverse' else torch.float32)
            t=torch.cat([ct.new_zeros(1),ct])[:-1];prefix=(t-t[z['b']]).exp()
        products=prefix*(logs.exp()*z['reward'][0]).sum(1)
        return -(products.flip(0) if mode=='reverse' else products).sum()/960
    if mode in ('local64','local32'):
        starts,group=torch.unique_consecutive(z['b'],return_inverse=True)
        offset=torch.arange(len(group),device='cuda')-z['b']
        index=(starts[:,None]+torch.arange(int(offset.max())+1,device='cuda')[None]).clamp(max=len(group)-1)
    opt=torch.optim.Adam([theta],lr=r['lr'])
    result=[];prev=torch.zeros_like(theta)
    for step in range(16):
        require_strict(torch)
        opt.zero_grad(set_to_none=True)
        objective=loss(theta)
        objective.backward()
        before=arr(theta);before_grad=arr(theta.grad)
        norm=torch.nn.utils.clip_grad_norm_([theta],1.,error_if_nonfinite=True)
        opt.step()
        m=opt.state[theta]
        result.append(dict(step=step+1,loss=float(objective.detach()),before=before,grad=before_grad,norm=float(norm),
            m=arr(m['exp_avg']),v=arr(m['exp_avg_sq']),after=arr(theta),max_delta=float((theta.detach()-prev).abs().max())))
        prev=theta.detach().clone()
    with torch.no_grad():
        y=theta.float()
        model=get_W48();ns['write'](model,y)
        d=diagnostics(ns,z,theta);other=diagnostics(ns,z,hist.to(dt))
        changed=d['arg']!=other['arg'];delta=(theta-hist.to(dt)).abs()
        return dict(mode=mode,rows=len(z['x']),theta=fingerprint(theta),adam=fingerprint(opt.state_dict()),
            weights=net_digest(model),history=result,loss=float(loss(theta)),hist_loss=float(loss(hist.to(dt))),against_old=dict(
            different=int((theta.float()!=hist).sum()),max=float(delta.max()),where=arr(torch.nonzero(delta==delta.max())[0]),
            max_q=float((d['q']-other['q']).abs().max()),actions=int(changed.sum()),min_margin=float(d['margin'].min()),
            old_margin=float(other['margin'].min()),median_margin=float(d['margin'].median())))
def main():
    setup()
    ns,z,hist,net,r,info=historical()
    variants=['strict','repeat','copy','reverse','double','full64','mv','local64','local32','floatprefix']
    save(M/'registration.json',dict(utc_basis='E-0112-M01',archive=digest(A/'seal.json'),code=digest(Path(__file__)),cuda=profile(torch),inputs=info,variants=variants,
        objective='eachnativefull / 42941 rows; 7 x 8 zero, lr .005, Adam 16. Comparing deterministic reductions only. Diagnostics do not replace M1.'))
    strict=None;res={}
    for v in variants:
        data=variant(v,ns,z,hist,net,r)
        record=save(M/(v+'.json'),data)
        if v=='strict':
            strict=data
            prev=read(e(110)/'controls/N49/closed.json')['trials'][0]
            print('previous',data['theta']==prev['theta'],data['adam']==prev['adam'])
            require(data['theta']==prev['theta'],'implementation drift')
        if v=='repeat':require(data['history']==strict['history'] and data['adam']==strict['adam'],'nonrepeatable')
        divergence={}
        for field in ('loss','grad','m','v','after'):
            divergence[field]=next((i+1 for i,(l,r0) in enumerate(zip(strict['history'],data['history'])) if l[field]!=r0[field]),None)
        res[v]=dict(sha=record,first_difference=divergence,**{k:v0 for k,v0 in data.items() if k!='history'})
        print(v,data['loss'],data['against_old'],flush=True)
    save(M/'comparison.json',res)
if __name__=='__main__':main()
