"""L-01. Compare signed byte streams with data identity and CUDA behavior on the same permitted training input."""
from sources112 import *
import io,ast,collections,history112
LOC=X/'checks/packing'/digest(Path(__file__))[:10]
def canonical_net(n):
    return {k:[str(v.dtype),list(v.shape),sha(v.detach().cpu().contiguous().numpy().tobytes())]for k,v in sorted(n.items())}
def zip_record(n):
    s=io.BytesIO();torch.save(n,s)
    b=s.getvalue()
    return b,torch.load(io.BytesIO(b),weights_only=True,map_location='cpu')
def package(w,maps):
    out={}
    for tag,n in [('dict',dict(w)),('ordered',collections.OrderedDict(w.items()))]:
        raw,rec=zip_record(n)
        out[tag]=dict(data=save(LOC/(tag+'.pt'),raw),canonical=canonical_net(rec),order=list(rec),container=type(rec).__name__)
    l,r=out.values()
    require(l['canonical']==r['canonical'] and l['order']==r['order'] and l['data']!=r['data'],'content and bytes')
    obj=maps['retry'][:11]
    x={'inputs':obj,'order':[k for k,t in obj]}
    y={'order':x['order'],'inputs':obj}
    a,b=encode_material(x),encode_material(y)
    require(a!=b and json.loads(a)==json.loads(b) and sha(pack(x))==sha(pack(y)),'JSON object')
    out['json']=dict(left=save(LOC/'direct.json',a),right=save(LOC/'keys.json',b),content=sha(pack(x)))
    require(sha(pack(x))!=sha(pack(dict(x,inputs=obj[::-1]))),'list order lost')
    corrupt={k:t.clone() for k,t in w.items()}
    at=next(k for k in corrupt if corrupt[k].dtype==torch.float32)
    corrupt[at].view(-1)[0]+=1.
    require(canonical_net(w)!=canonical_net(corrupt),'tensor flip')
    return out
def scope():
    rec=read(X/'archive-versions/seal.json')
    require(rec['versions']==digest(X/'archive-versions/versions.json'),'registered')
    files=read(X/'archive-versions/versions.json')
    versions={}
    for key,s in files.items():
        p=V/key;now=F/key
        require(digest(p)==s['old'] and digest(now)==s['current'],'source '+key)
        if s['current']==s['old']:continue
        obs={}
        for tube,path in [('then',p),('now',now)]:
            obs[tube]={n.name:sha(ast.dump(n).encode()) for n in ast.parse(path.read_text('utf-8-sig')).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
        diff=sorted(k for k,v in obs['then'].items() if v!=obs['now'].get(k))
        require(diff==sorted(s['changed']),'functions')
        versions[key]=dict(old=s['old'],new=s['current'],ast=obs,changed=diff)
    return dict(observed=len(files),versions=versions)
def compare_fit():
    setup()
    maps,descriptor=bundle(LAYOUT,'A')
    cfg=blocks(read(X/'resolved.json')['registrations'][D25])[0]
    parent=archival('B12')
    key=pin(LOC,dict(device=profile(torch),cut=17,spec=cfg,teacher=digest(checked_index()['B12']),
        archive=digest(A/'seal.json'),maps=descriptor['raw'],rule='Same B12, 16 full starts plus one partial, old vs new width=4 pooled update. No B12 from A/B.'),
        [Path(__file__),*RETRY_CODE,X/'sources112.py',X/'materials112.py',X/'resolved.json',X/'archive-versions/versions.json',V/'pooled_groups.py',F/'pooled_groups.py'])
    versions=scope()
    blobs=package(parent,maps)
    old=basic()
    current=basic()
    history112.extract(F/'pooled_groups.py',['partition','fit_equal_groups','fit_pooled'],current)
    reports=[]
    for mode,ns in [('historical',old),('current',current)]:
        l=new_learner(parent,cfg)
        q,rows=configure(cfg,maps,None)
        begin(q,cfg)
        f=fastfit112.Forward(l)
        h={};recs=[]
        def post(opt,args,kwargs):
            recs.append(dict(grad=fingerprint([p.grad for p in l.net.parameters()]),net=net_digest(l.net),
                    adam=fingerprint(opt.state_dict()),rng=fingerprint(l.rng.getstate())))
        hook=l.optim.register_step_post_hook(post)
        train,proof=sample_groups(l,q,h,cfg,limit=17,rows=rows,fit=ns['fit_pooled'],collect=f)
        hook.remove()
        require(l.updates==34 and train[-1]['applied']==2 and train[-2]['applied']==32,'partial group')
        state=full(l,q,h)
        reports.append(dict(probe=proof,trace=recs,parts={k:fingerprint(v) for k,v in state.items()},
                       tape=save(LOC/(mode+'.z'),zlib.compress(tape_text(train))),commands=l.commands,updates=l.updates))
        print(mode,l.commands,l.updates,net_digest(l.net),flush=True)
        save(LOC/(mode+'.json'),reports[-1])
    require(reports[0]==reports[1],'pooled_groups')
    save(LOC/'verified.json',dict(registration=key,versions=versions,packing=blobs,comparison=reports[0]))
    print('matched',name(LOC),len(versions['versions']))
if __name__=='__main__':compare_fit()
