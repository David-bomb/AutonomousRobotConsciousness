"""Independent materializations of the two historical blends. No donor file is read by an A/B worker."""
from rollout112 import *
OFFSHOOT=X/'preparations'
MIX={'mean22':[FAM+'-r2',GRAD],'modules':[D25,GRAD,FAM+'-r2']}
MCODE=R_CODE+[Path(__file__),F/'module_merge.py',F/'mean_initialization.py']
def mix_proof():return X/'checks'/('mix-'+digest(Path(__file__))[:10]+'.json')
def blend(key,states):
    require(len(states)==len(MIX[key]) and len(states) in (2,3),'mix inputs')
    first=states[0]
    require(all(list(t)==list(first) for t in states),'param names/order')
    result={};rule={}
    for k,t in first.items():
        require(all(s[k].dtype==t.dtype and s[k].shape==t.shape and torch.isfinite(s[k]).all() for s in states),k)
        if key=='modules' and not k.startswith('head.0.'):
            require(k.startswith(('head.2.','layers.')),k)
            v=t.cpu().clone();rule[k]='D25'
        else:
            def combine(device):
                mats=[s[k].to(device=device,dtype=torch.float64) for s in states]
                v=(mats[0]+mats[1])*.5 if key=='mean22' else (mats[0]+mats[1]+mats[2])/3
                return v.to(device='cpu',dtype=t.dtype)
            v=combine('cuda')
            require(torch.equal(v,combine('cpu')),'device rounded differently')
            rule[k]='mean-float64'
        result[k]=v
    return result,rule
def control_mix():
    setup();r={}
    legacy=read(X/'resolved.json')['origins']
    load_weights=lambda p:torch.load(p,map_location='cpu',weights_only=True)['state']
    for k,parents in MIX.items():
        old=[F/'runs'/a/'131072/weights.pt' for a in parents]
        ref=D/legacy[k][0]
        weights,rule=blend(k,list(map(load_weights,old)))
        expect=load_weights(ref)
        require(fingerprint(weights)==fingerprint(dict(expect)) and all(torch.equal(weights[n],v) for n,v in expect.items()),'mix formula')
        r[k]=dict(archive=digest(ref),sources={name(p):digest(p) for p in old},weights=initial_weights(weights),rule=rule)
        print(k,r[k]['weights'])
    save(mix_proof(),r)
def mixes(key):
    return [verified_transfer(HEAD,a,131072) for a in MIX[key]]
def mix_reg(key):
    t=read(mix_proof())[key]
    paired_register(OFFSHOOT/key,dict(stage=key,program=MIX[key],points=[pair_input(x) for x in mixes(key)],
             seed=95002,rule=t['rule'],initial='no optimization, fresh Adam projected onto the result'),[*MCODE,mix_proof()])
def mix_it(key,arm):
    setup();root=OFFSHOOT/key;reg,spec=registered_spec(root)
    sources=mixes(key)
    opened=own_input(root,arm,[p for s in sources for p in packed_parent(s,arm)]+peer_inputs(root,[key]))
    points=[source_receipt(s,arm)[:2] for s in sources]
    parents=[receipt(m) for m,s in points]
    require(parents==spec['points'],'blended origins')
    weights,rule=blend(key,[s['net'] for m,s in points])
    require(rule==spec['rule'],'layer choice')
    learner=Fitting(weights)
    st=learner.state();verify_off(st)
    parents=[s['key'] for s in parents]
    t=dict(registration=reg,branch=key,unit='transform',budget=0,codec='zlib',seed=95002,parent=parents)
    m,_,_,_=commit(root/arm/key,t,st,pack(rule),dict(program=MIX[key],rule=rule))
    wait_peer(root,arm,key,receipt(m))
    save(root/arm/'read-set.json',sorted(opened))
    save(root/arm/'done.json',dict(registration=reg,blend=receipt(m)))
if __name__=='__main__':
    if sys.argv[1]=='control':control_mix()
    elif sys.argv[1]=='run':
        for k in MIX:mix_reg(k);run_pair(Path(__file__),OFFSHOOT/k,[k])
    else:mix_it(*sys.argv[1:])
