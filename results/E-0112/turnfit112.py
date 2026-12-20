"""T46. Per-parent neuron choice, re-encoded first actions and identical draw contract."""
from reencode112 import *
TFCODE=CODE_RE+[Path(__file__),*tail_inputs()]
def start_train(arm):
    if arm=='hist':
        base=t_control();p=read(base/'verified.json')
        require(p['registration']==digest(base/'registration.json') and digest(base/'data.z')==p['data'],'historical T46 proof')
        meta=json.loads(zlib.decompress((base/'data.z').read_bytes()))
    else:
        meta,p=bundle(T_BANK,arm);base=T_BANK/arm
    require(len(meta['blocks'])==48,'start count')
    vs=[read_probe(base/'start'/k,meta['blocks'][k]) for k in sorted(meta['blocks'])]
    z={key:torch.from_numpy(np.concatenate([v[key] for v in vs])) for key in ('head','r','q')}
    return z,p['detail']
def start_files(arm):
    return layout_files(arm,T_BANK)+[T_BANK/arm/'start'/k for k in bundle(T_BANK,arm)[0]['blocks']]
def head_policy(parent,x,units):
    d=dict(policy=lambda *_:mknet(parent),LEADER=Path('unused'),UNITS=units,SEED=95002,torch=torch)
    registered('service_head_training.py','limited fresh',d)
    e=dict(torch=torch,UNITS=units,OFFSET=12.,INIT=d['fresh'])
    registered('service_start_units.py','fresh',e)
    return e['fresh'](x).cuda()
@torch.no_grad()
def determine(parent,z,x,cfg):
    cpu=act.cpu_policy(parent)
    q=torch.cat([cpu.head(v) for v in z['head'].split(32)])
    require(torch.equal(q,z['q']),'teacher logits')
    net=act.cuda_policy(parent)
    hits={}
    for role,features_ in [('native',x),('transforms',z['head'])]:
        hits[role+'_cpu']=(cpu.head[0](features_)>0).sum(0).tolist()
        hits[role+'_cuda']=(net.head[0](features_.cuda())>0).sum(0).tolist()
    candidates=[j for j in range(128) if all(v[j]==0 for v in hits.values())]
    return candidates[:16],dict(rows=len(x),hits=hits,silent=candidates,old_now_active=[j for j in cfg['units'] if j not in candidates])
@torch.no_grad()
def start_effect(before,after,x):
    v=x.cuda();q=before.head(v);r=after.head(v)
    return dict(n=len(x),changed=int((q.argmax(1)!=r.argmax(1)).sum()),delta=float((q-r).abs().max()),before=fingerprint(q),after=fingerprint(r))
class StartData:
    def __init__(self,z,items,cfg):
        self.items=items;self.x=z['head'].cuda()
        self.api=prep_api().margin;self.target=self.api.target(z['q'],z['r'],8).cuda()
        self.items.update(target=fingerprint(self.target),r=fingerprint(z['r']),q=fingerprint(z['q']))
        d=dict(ARMS=cfg['arms']);registered('service_turn_start_train.py','sample',d);self.draw=d['sample']
    def pick(self,rng):return self.draw(rng,None,'rotate')
    def loss(self,net,u):
        idx=torch.as_tensor(u,device='cuda')
        return self.api.objective(net.head(self.x[idx]),self.target[idx])
def fit_start(folder,arm,key,origin,mat,rule):
    k='T46';seed=rule['seed'];cfg=late_config()[k];weights=origin[1]['net']
    z,source,px,coverage=mat
    require(source['actors'][1]==initial_weights(weights)==coverage['parent'],'T46 R45')
    require(z['head'].shape==(7680,627) and z['q'].shape==z['r'].shape==(7680,8),'rows')
    chosen,report=determine(weights,z,px,cfg)
    save(folder/arm/'activation.json',report)
    require(len(chosen)==16,'need 16 inactive units')
    if arm=='hist':require(chosen==cfg['units'],'archived silent selection')
    l=Fitting(weights,seed);l.net=head_policy(weights,z['head'],chosen)
    l.optim=torch.optim.Adam(l.net.parameters(),lr=cfg['lr'])
    init=tensor_tree(l.net.state_dict())
    old=act.cuda_policy(weights)
    panel=dict(native=px,rotations=z['head'])
    effect={field:start_effect(old,l.net,x) for field,x in panel.items()}
    require(all(v['changed']==0 and v['delta']==0. for v in effect.values()),'first transform changed commands')
    d=StartData(z,dict(units=chosen,source=source['policy'],slots=slots(chosen),original=initial_weights(weights),
               panel=sha(pack(coverage)),activation=sha(pack(report)),before=effect,initial=net_digest(l.net)),cfg)
    save(folder/arm/'T46-inputs.json',d.items)
    results={};draws=[];metrics=[];prior=origin[0]['semantic']
    for b in rule['thresholds']:
        token='T46-'+str(b)
        res=advance_fit(d,folder/arm,token,k,key,prior,l,b,seed,folder/'STOP')
        m,st,tape,details=res
        if arm!='hist':wait_peer(folder,arm,token,receipt(m))
        prior=m['semantic']
        for line in tape.splitlines():
            r=json.loads(line);draws+=r['indices'];metrics.append((r['loss'],r['norm']))
        require(len(draws)==96*b and all(int(v)%8<4 for v in draws),'orientation')
        results[str(b)]=dict(proof=receipt(m),end=m['end'],delta=check_delta(init,st['net'],'units',chosen),effect={k:start_effect(old,l.net,x) for k,x in panel.items()},
             nonzero=details['nonzero'],loss=details['loss'],draws=sha(np.asarray(draws,dtype='<i8').tobytes()),metrics=sha(np.asarray(metrics,dtype='<f8').tobytes()))
    return res,results
def control_turn():
    setup();k='T46';rule=schedule()[k];origin=history_parent('R45')
    base=X/'checks/start-fit'/digest(Path(__file__))[:10]
    spec=dict(scope='T46',parent=origin[0],rule=rule,archive=digest(A/'seal.json'),device=profile(torch))
    reg=pin(base,spec,TFCODE+[history_config(k),profile_base(k,True)/'verified.json',t_control()/'verified.json'])
    start,src=start_train('hist');panel,tr,stats=view_data(k,'hist')
    res,track=fit_start(base,'hist',reg,origin,(start,src,panel['head'],stats),rule)
    out={}
    for b in rule['thresholds']:
        step=str(b);d=base/'hist'/('T46-'+step);data=obtain(d,read(d/'contract.json'));ref=hpoint(k,b)
        his,_=strict_ref(k,b)
        values=dict(weights=initial_weights(his['net'])==data[0]['weights'],adam=fingerprint(his['adam'])==fingerprint(data[1]['adam']),
               draws=ref['files']['draws.bin']==track[step]['draws'],metrics=ref['files']['metrics.bin']==track[step]['metrics'])
        out[step]=values
        save(base/(step+'.json'),values);print(k,b,values,flush=True)
        require(all(values.values()),'T46 reference')
    save(base/'verified.json',dict(registration=reg,proof=out,track=track));print(name(base),flush=True)
def unit_files(arm):return [WAY/'T46'/arm/'T46-inputs.json',*packed_parent(pathspec('T46'),arm)]
def own_units(arm):
    spec=read(WAY/'T46'/arm/'T46-inputs.json')
    q=source_receipt(pathspec('T46'),arm)[0]
    require(spec==q['identity']['inputs'] and slots(spec['units'])==spec['slots'],'T46 assignment')
    return spec['units']
def register_turn(k):
    root=WAY/k
    spec=dict(key=k,actor=PREV[k],source=pair_input(pathspec(PREV[k])),maps=read(LAYOUT/'verified.json')['raw'],rule=schedule()[k])
    if k=='T46':spec.update(vectors=read(T_BANK/'verified.json')['raw'],baseline=read(profile_base(k,False)/'verified.json')['raw'])
    return paired_register(root,spec,TFCODE+raw_inputs())
def turn_arm(k,arm):
    setup();root=WAY/k;reg,spec=registered_spec(root)
    parent=pathspec(PREV[k])
    tags=[k+'-'+str(n) for n in spec['rule']['thresholds']]+['score']
    extra=start_files(arm)+view_files(k,arm) if k=='T46' else unit_files(arm)
    opened=own_input(root,arm,[*raw_inputs(),*layout_files(arm),*plan_input(),*tail_inputs(),*peer_inputs(root,tags),*packed_parent(parent,arm),*extra])
    first=source_receipt(parent,arm)
    require(receipt(first[0])==spec['source'] and spec['rule']==schedule()[k] and spec['key']==k,'wrong donor')
    rows,layout=bundle(LAYOUT,arm)
    require(layout['raw']==spec['maps'],'data')
    if k=='T46':
        require(spec['vectors']==bundle(T_BANK,arm)[1]['raw'] and spec['baseline']==bundle(profile_base(k,False),arm)[1]['raw'],'material')
        start,src=start_train(arm);panel,tr,stats=view_data(k,arm)
        res,report=fit_start(root,arm,reg,first,(start,src,panel['head'],stats),spec['rule'])
    else:res,report=prepared_online(root,arm,k,reg,first,rows,spec['rule'],units=own_units(arm))
    local_assess(root,arm,k,res,reg,report,opened)
if __name__=='__main__':
    labels,mode=sys.argv[1:3]
    for k in labels.split(','):
        require(k in ('T46','R46'),'phase')
        if mode=='control':control_turn()
        elif mode=='run':register_turn(k);run_pair(Path(__file__),WAY/k,[k]);compare_late(k)
        else:turn_arm(k,mode)
