"""Training-only, per-policy activation panels and the adaptive E50 transform. No old labels in live lanes."""
from paired112 import *
import local112
T110=e(110)
T111=e(111)
AXISFILES=[Path(__file__),T111/'panels111.py',T111/'finish111.py',T110/'final110.py',
          *[F/(k+'.py') for k in ('service_startdelta49','service_linear48','service_axisstart49')]]
def cpu_policy(state):
    return mknet(state).requires_grad_(False)
def train_play():
    e=SimpleNamespace(torch=torch,course=course,batch=batch,encode=observation)
    ns=dict(torch=torch)
    history112.extract(T111/'panels111.py',['features_of','play'],ns)
    return lambda fn,rows:ns['play'](e,fn,rows)
def summary_tensor(z):
    return {k:dict(shape=list(v.shape),dtype=str(v.dtype),content=fingerprint(v)) for k,v in z.items()}
@torch.inference_mode()
def live_panel(state,rows,folder):
    """Match E-0111 on the first observation of each public view, include full command ledgers separately."""
    net=cpu_policy(state)
    require(len(rows)==960 and len(set(v['task_id'] for v in rows))==960 and all('train' in r['name'] for r in rows),'training only')
    play=train_play()
    tapes=[];groups=[]
    for j in range(0,960,96):
        part,values=play(net,rows[j:j+96])
        require([v['name'] for v in part]==[r['name'] for r in rows[j:j+96]],'order')
        tapes.extend(part);groups.extend(values)
        print(utc(),folder.name,j+96,sum(t['success'] for t in tapes),flush=True)
    x=torch.stack([r[0] for u in groups for r in u])
    y=torch.stack([r[1] for u in groups for r in u])
    idx=torch.repeat_interleave(torch.arange(960),torch.tensor(list(map(len,groups))))
    step=torch.tensor([j for u in groups for j in range(len(u))])
    action=y.argmax(1)
    won=torch.tensor([bool(f['success']) for f in tapes])[idx]
    require(torch.equal(x[:,623]>0,step==0) and sum(step==0)==960,'first-step feature')
    require(all((not f['success'] or len(u)==f['steps']) and f['commands'].startswith(''.join(str(r[2]) for r in u)) for u,f in zip(groups,tapes,strict=True)),'terminals')
    require(torch.equal(net.head(x).argmax(1),action),'cached logits')
    z=dict(head=x,q=y,action=action,index=idx,step=step,won=won)
    stats=dict(tape=save(folder/'trips.json',tapes),parent=initial_weights(state),inputs=sha(pack(rows)),summary=summary_tensor(z),
               rows=len(x),wins=sum(u['success'] for u in tapes),commands=sum(u['steps'] for u in tapes),
               repeats=sum(u['steps']-len(g) for g,u in zip(groups,tapes,strict=True)))
    save(folder/'panel.json',stats)
    return z,stats
def cuda_policy(st,training=False):
    net=Navigator().cuda()
    net.load_state_dict(st)
    return net.requires_grad_(training).train(training)
def east_api():
    ctx=dict(torch=torch,RIDGE=.1,GROUPS={'east':[1]},OFFSET=4.)
    for k,s in [('service_startdelta49','ridge center'),('service_axisstart49','contrasts install')]:
        history112.extract(F/(k+'.py'),s.split(),ctx)
    return SimpleNamespace(**ctx)
def perform_fold(st,units,excluded,direct=None):
    net=cuda_policy(st);first,last=net.head[0],net.head[2]
    if direct:
        require(not set(direct)&set(excluded),'excluded')
        first.weight[direct]=0;first.bias[direct]=0;last.weight[:,direct]=0.
        return net,direct
    require(9<=len(units)<=16 and not set(units)&set(excluded) and len(units)==len(set(units)),'fold')
    out=last.weight[:,units].double()
    m=out@first.weight[units].double()
    b=out@first.bias[units].double()+4.
    first.weight[units[:8]]=m.float();first.bias[units[:8]]=b.float()
    first.weight[units[8:]]=0.;first.bias[units[8:]]=0.
    last.weight[:,units]=0.;last.weight[:,units[:8]]=torch.eye(8,device='cuda')
    last.bias-=4.
    return net,units[8:]
@torch.no_grad()
def adaptive_fold(st,panel,exclusions,fixed):
    t=torch;net=cuda_policy(st);x=panel['head'].cuda();first=panel['step'].cuda()==0
    h=net.head[0](x);q=net.head(x);actions=q.argmax(1)
    require(torch.equal(actions.cpu(),panel['action']) and int(first.sum())==960,'training action discrepancy')
    hits=(h>0).sum(0).tolist()
    order=sorted([u for u in range(len(hits)) if u not in exclusions and hits[u]>=.85*len(x)],key=lambda u:(-hits[u],u))
    trace=[];use=[];current=q
    for u in order:
        if len(use)>=16:break
        estimate=current+h[:,u,None].clamp(max=0)*net.head[2].weight[:,u]
        diff=int((estimate.argmax(1)!=actions).sum())
        trace.append(dict(unit=u,positive=hits[u],changes=diff))
        if not diff:use.append(u);current=estimate
    def stats(rule,take,direct=None):
        output,sp=perform_fold(st,take,exclusions,direct)
        after=output.head(x)
        delta=after.argmax(1)!=actions
        return dict(kind=rule,take=take,exclude=exclusions,spare=sp,first=int(delta[first].sum()),later=int(delta[~first].sum()),
                    total=len(x),maximum=float((q-after).abs().max()))
    original=None if set(fixed)&set(exclusions) else stats('original',fixed)
    chosen=None
    for n in range(len(use),8,-1):
        cand=stats('train',use[:n])
        if not cand['first']+cand['later']:chosen=cand;break
    if chosen is None:
        dead=[u for u,h in enumerate(hits) if h==0 and u not in exclusions]
        if dead:chosen=stats('direct',[],dead[:1])
    return dict(hits=hits,search=trace,f=original,a=chosen)
@torch.no_grad()
def apply_east(st,u46,panel,recipe):
    actor=cuda_policy(st);teacher=cuda_policy(u46)
    require(all(torch.equal(v,teacher.state_dict()[k]) for k,v in actor.state_dict().items() if k!='head.0.weight'),'RN49 vs U46 trunk')
    net,sp=perform_fold(st,recipe['take'],recipe['exclude'],recipe['spare'] if recipe['kind']=='direct' else None)
    ax=east_api()
    require(sp==recipe['spare'],'assigned units')
    first=panel['step']==0
    x=panel['head'][first].cuda();later=panel['head'][~first].cuda()
    require(len(x)==960 and (later[:,623]==0).all() and (x[:,623]==1).all(),'history')
    keep=(torch.arange(960)%5!=0).cuda()
    q=actor.head(x);target=teacher.head(x)
    cols=list(range(544,615))
    coef=ax.contrasts(ax.ridge(x[keep][:,cols],ax.center(target[keep]-q[keep])))
    after_fold=net.head(later)
    late=int((after_fold.argmax(1)!=actor.head(later).argmax(1)).sum())
    start=int((net.head(x).argmax(1)!=q.argmax(1)).sum())
    require(late==recipe['later'] and start==recipe['first'],'compression effects')
    u=sp[1] if len(sp)>1 else sp[0]
    f=net.head[0];b=1+coef[:,1].abs().sum()
    f.weight[u,cols]=coef[:,1];f.weight[u,623]=b;f.bias[u]=-b
    ax.install(net,[None,u],'east',1.)
    require(torch.equal(after_fold,net.head(later)) and not net.head[0](later)[:,u].relu().any(),'later activation')
    meta=dict(ridge=.1,fit=int(keep.sum()),columns=cols,teacher=fingerprint(target),unit=u,coef=fingerprint(coef),later=len(later),
              start_before=start,later_before=late,start_after=int((net.head(x).argmax(1)!=q.argmax(1)).sum()),changed_by_teacher=int((q.argmax(1)!=target.argmax(1)).sum()),
              theta=coef.cpu().tolist(),selection=recipe)
    return tensor_tree(net.state_dict()),meta
def rn_input(mode):
    base=X/'local'/('RN49-'+mode)
    cfg=read(base/'registration.json')
    ident=dict(registration=digest(base/'registration.json'),branch=base.name,parent=cfg['parent'],budget=cfg['cfg']['budget'],seed=cfg['seed'],unit='groups',width=4)
    m,st,tape,detail=load(base,ident)
    closure=read(base/'closure.json')
    require(closure['key']==m['semantic'] and set(closure['parts'])==set(m['parts']) and all(closure['parts'].values()) and closure['summary']['weights']==m['weights'],'RN49 boundary')
    return m,st['net']
def numeric_dir():return X/'numerical-end'/digest(Path(__file__))[:10]
def panel_anchor(side):
    setup();root=numeric_dir();dest=root/side
    m,st=rn_input(side)
    if side=='pre':require(initial_weights(st)==initial_weights(archival('RN49')),'primary RN49-pre control')
    teacher=archival('U46')
    r=read(F/'axisstart49/registration.json')
    excluded=read(F/'turn-start45/registration.json')['units']
    rows=read(CASES)['native']
    require(r['ridge']==.1 and r['columns']==[623] and r['denom']==128,'axis')
    spec=dict(scope='RN49 local policy, fixed teacher U46, recomputed own 960 training rides, fixed and recalculated fold',
        strict=profile(torch),start=receipt(m),teacher=initial_weights(teacher),exclude=excluded,fixed=r['units'],seed=95002,
        train=digest(CASES),archive=digest(A/'seal.json'),code=seal_code([*AXISFILES,X/'local112.py',X/'online112.py']),M1=dict(budget=1024,columns=[623]))
    save(dest/'registration.json',spec)
    z,meta=live_panel(st,rows,dest)
    fold=adaptive_fold(st,z,excluded,r['units'])
    save(dest/'fold.json',fold)
    for k in ('f','a'):
        rule=fold[k]
        require(rule and rule['first']==rule['later']==0,'fold changed '+k)
        out,report=apply_east(st,teacher,z,rule)
        report.update(weights=initial_weights(out),file=save(dest/(k+'.pt'),encode(dict(net=out))))
        save(dest/(k+'.json'),report)
        print(side,k,report['weights'],report['unit'],report['start_after'],flush=True)
        if side=='pre' and k=='f':require(report['weights']==initial_weights(archival('E50')),'historical E50 differs')
    save(dest/'verified.json',dict(fold=digest(dest/'fold.json'),panel=digest(dest/'panel.json'),outputs={k:digest(dest/(k+'.json')) for k in ('f','a')}))
if __name__=='__main__':
    for s in sys.argv[1].split(','):panel_anchor(s)
