"""M-30 / H-04. Derive fixed late column restrictions from encoder and move order, independent of weights."""
from scope112 import *
import cutlist112
import dataclasses,math
HERE=Path(__file__);BASE=X/'checks/fixed-columns'/digest(HERE)[:10]
def run():
    early=read(X/'early/registration.json')['code']
    src=[D/'maze/interface.py',D/'maze/environment.py',e(18)/'policy.py',e(94)/'policy_impl.py',e(94)/'episodes.py']
    require(all(early[name(p)]==digest(p)for p in src),'registered boundary')
    sys.path[:0]=[str(e(18)),str(e(94)),str(D)]
    import policy_impl as actor,policy,torch,numpy as np
    import maze.interface as public
    torch.set_num_threads(1);torch.manual_seed(95002)
    require([Path(m.__file__)for m in (actor,policy,public)]==[src[3],src[2],src[0]],'module path')
    reg=read(X/'late-plan/verified.json')
    require(digest(X/'late-plan/schedule.json')==reg['schedule'],'late program')
    program=read(X/'late-plan/schedule.json')
    cols=lambda k:program[k]['cols']
    source=[F/s for s in ('service_radial47.py','service_symmetry47.py','service_columns48.py','service_lesson48.py','service_turntune48.py','turntune48/registration.json')]
    files=[*src,*source,HERE,Path(cutlist112.__file__),X/'early/registration.json',X/'late-plan/verified.json',X/'late-plan/schedule.json']
    r=save(BASE/'registration.json',dict(bound={name(p):digest(p)for p in files},intent='Synthetic observations only. No weights loaded, fitting, rollout or dev.'))
    fields=[v.name for v in dataclasses.fields(policy.BlindView)]
    require(set(fields)=={v.name for v in dataclasses.fields(public.Observation)}-{'fuel','health'},'hidden')
    obs=public.Observation(('??????','?...??','?.A.??','?...??','??????'),('...','.A.','...'),(2,2),3,2,None,None,100,100,None,None)
    sample=policy.BlindView.observe(obs)
    def state(**kw):return actor.encode(policy.BlindView.observe(dataclasses.replace(obs,**kw)))
    require(actor.SYMBOLS=='?#.ABFR'and actor.SIDE==64,'codes')
    for f,h in [(0,0),(1,100),(99,2),(50,1)]:
        other=policy.BlindView.observe(dataclasses.replace(obs,fuel=f,health=h))
        require(sample==other and all(np.array_equal(a,b) for a,b in zip(actor.encode(other),actor.encode(sample))),'hidden input')
    offsets=[4+m.value[0]+3*m.value[1]for m in actor.MOVES]
    require(set(offsets)==set(range(9))-{4},'positions')
    model=actor.Navigator().cpu().eval()
    w=model.head[0].in_features
    at=w-83
    require(at==544 and model.head[0].out_features==128,'width')
    def column(j,k):return at+8+7*j+actor.SYMBOLS.index(k)
    windows=[column(j,k)for j in range(9)for k in 'FR']
    wall=[column(j,'#')for j in range(9)if j!=4]
    ranges=[at+4,at+6]
    service=[column(j,k)for k in 'FR'for j in offsets]+[column(4,k)for k in 'FR']+ranges
    require(cols('RN49')==service==read(source[-1])['columns']and cols('R44')==windows and cols('R45')==wall,'service inputs')
    require(cols('R47')==cols('R48')==list(range(512,at))and cols('M1')==[at+71+8],'feature groups')
    inputs=[];proof={}
    for i in range(9):
        for c in '#FR':
            chars=list('....A....');chars[i]=c;window=tuple(''.join(chars[j:j+3])for j in (0,3,6))
            v=state(window=window)
            require(v[2][column(i,c)-at]==1 and not v[2][4:8].any(),'window versus availability')
            inputs.append(v)
    for fd,rd in [(None,None),(0,None),(None,0),(2,9),(21,None),(None,11)]:
        v=state(fuel_distance=fd,repair_distance=rd)
        expect=[v0 for d in (fd,rd)for v0 in ([0.,0.]if d is None else [math.log1p(d)/math.log1p(30),1.])]
        require(np.allclose(v[2][4:8],expect,rtol=0,atol=1e-7)and not any(v[2][j-at]for j in windows),'distance routing')
        inputs.append(v)
    for i,m in enumerate([*actor.MOVES,None]):
        v=state(last_move=m,moved=None if m is None else True)
        require(np.argmax(v[2][71:80])==i and v[2][79]==(m is None),'start')
        inputs.append(v)
    batch=list(actor.batch(inputs,'cpu'));seen={}
    def hook(k):
        def collect(layer,args):seen[k]=args[0].detach().clone()
        return collect
    handles=[layer.register_forward_pre_hook(hook(i))for i,layer in enumerate(model.layers)]
    handles.append(model.head.register_forward_pre_hook(hook('head')))
    try:
        with torch.no_grad():
            y=model(*batch);saved={k:v.clone() for k,v in seen.items()}
            require(torch.equal(seen['head'][:,at:],batch[2]),'actual concatenation')
            require(seen[0][:,0,0,0].all().item()and not seen[0][:,1:,0,0].any().item(),'unknown is a valid cell')
            batch[0][:,5:,:]=6;batch[0][:,:,6:]=7
            out=model(*batch)
            require(torch.equal(out,y) and all(torch.equal(saved[k],seen[k])for k in saved),'padding')
            for k in range(3):
                x=seen[k];require(not x[:,:,5:,:].any().item()and not x[:,:,:,6:].any().item(),'padding layer')
    finally:
        for h in handles:h.remove()
    require(state(memory=tuple('?'*64 for _ in range(64)))[0].shape==(64,64),'max size')
    for h,w in ((65,6),(5,65)):
        try:state(memory=tuple('?'*w for _ in range(h)))
        except ValueError:pass
        else:raise ValueError('overflow')
    proof=dict(registration=r,contracts=fields,window=windows,walls=wall,distance=ranges,availability=[549,551],RN49=service,
         window_tests=27,far_tests=6,move_tests=9,hidden_tests=4,masked_layers=3,padded_entries=len(inputs),
         maximum=[64,64],rejected_sizes=2,route='RN49 is a fixed feature restriction. It includes both distances. The two availability flags remain inputs but are not RN49 update columns.')
    print(name(BASE),save(BASE/'verified.json',proof),proof)
if __name__=='__main__':run()
