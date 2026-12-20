from late110 import *
def skill(e,k,a,p,r):
    t=e.torch
    raw,m=load(e,'U46',a,p)
    z,m0=load(e,'W48',a,p)
    sample={key:v[raw['amount']==2]for key,v in raw.items()}
    w=z['won']>0
    check(int(w.sum())==19039 and len(sample['action'])==4627,'double')
    net=model(e,p)
    x=t.cat([sample['head'],z['head'][w]]).cuda()
    command=t.cat([sample['action'],z['action'][w]]).cuda()
    change=sample['change']>0
    pick=change&(sample['group']<4)
    check(int(pick.sum())==2*read(oldfile(F/'twotapes48/result.json'))['counts']['accepted'],'picks')
    gap=functions(e,'service_detour48','gap').gap
    inp=list(range(544,627))
    lesson=functions(e,'service_skillorder48','params predict loss order',dict(gap=gap,INPUT=inp,PRESERVE=r['protect'],HALF=128))
    check(all(lesson.order('reverse',s)==1 for s in range(128)),'phase')
    q=net.head(x)
    n=len(change)
    divergence=(q.argmax(1)!=command).cpu()!=t.cat([change,t.zeros(int(w.sum()),dtype=t.bool)])
    mismatch=int(divergence.sum())
    if a=='hist':check(mismatch==0,'Double tape actor')
    margin=(gap(q,command)*.5).clamp(min=.005,max=.05)
    margin[:n][change.cuda()]=.025
    u=dict(x=x,a=command,h=net.head[0](x),w=net.head[2].weight,bias=net.head[2].bias,q=q,local=x[:,inp].contiguous(),target=margin,
        k=n,plain=(~change).cuda(),masks={'all':pick.cuda()},changes=change.cuda())
    delta=lesson.params(u,'local').requires_grad_(True)
    opt=t.optim.Adam([delta],lr=r['lr'])
    ids=np.arange(len(x),dtype='<i8')
    def step(i):return ids,*grad(t,opt,lesson.loss(u,delta,'local'),[delta])
    def materialize():
        out=model(e,p)
        out.head[0].weight[:,inp]+=delta.detach()
        check(t.allclose(out.head(x),lesson.predict(u,'local',delta.detach()),atol=2e-5),'skill')
        return out
    return SimpleNamespace(optim=opt,step=step,materialize=materialize,learned=lambda:dict(delta=delta.detach()),
        data=dict(panel=m,protected=m0,rows=len(x),lr=r['lr'],double=n,targets=int(pick.sum()),native=int(w.sum()),margin=record(margin),
                  changed_mask_mismatch=mismatch,protected_mismatch=int(divergence[n:].sum()),recorded_change_already_correct=int(divergence[:n][change].sum())))
def axis(e,k,a,p,parents,r):
    t=e.torch
    z,m=load(e,'E50',a,p)
    starts=z['step']==0
    x=z['head'][starts].cuda()
    later=z['head'][~starts].cuda()
    check(len(later)==43720 and len(x)==960 and (x[:,623]==1).all() and (later[:,623]==0).all(),'axis')
    actor=model(e,p)
    teacher=model(e,parents['U46'])
    check(all(t.equal(v,teacher.state_dict()[key]) for key,v in actor.state_dict().items() if key!='head.0.weight'),'paired RN49 and U46')
    keep=(t.arange(960)%5!=0).cuda()
    q=actor.head(x)
    desired=teacher.head(x)
    columns=list(range(544,615))
    ridge=functions(e,'service_startdelta49','ridge center',dict(RIDGE=r['ridge']))
    collapse=functions(e,'service_linear48','collapse',dict(UNITS=read(oldfile(register('T46')))['units'],OFFSET=4.)).collapse
    axis=functions(e,'service_axisstart49','contrasts synth install',dict(ACTOR=p.parent,UNITS=r['units'],collapse=collapse,policy=lambda path,device:model(e,path,device),
          GROUPS={'east':[1]},COLUMNS=columns))
    y=ridge.center(desired[keep]-q[keep])
    coefs=axis.contrasts(ridge.ridge(x[keep][:,columns],y))
    folded,_=axis.synth(dict(x=x),coefs,'fold')
    net,spare=axis.synth(dict(x=x),coefs,'east')
    axis.install(net,spare,'east',1.)
    check(t.equal(net.head(later),folded.head(later)) and not net.head[0](later)[:,spare].relu().any(),'nonstart effect')
    fold_effect=int((net.head(later).argmax(1)!=actor.head(later).argmax(1)).sum())
    mismatch=int((q.argmax(1).cpu()!=z['action'][starts]).sum())
    if a=='hist':check(fold_effect==mismatch==0,'Fold')
    if fold_effect:print('Fixed-basis diagnostic only. Historical later action invariant fails',a,fold_effect,flush=True)
    stats=dict(panel=m,rows=len(x),later=len(later),fit=int(keep.sum()),columns=columns,coef=record(coefs),selection='east128',teacher=record(desired),
               start_mismatch=mismatch,teacher_decisions=int((desired.argmax(1)!=q.argmax(1)).sum()),fold_later_changed=fold_effect,
               fold_start_changed=int((folded.head(x).argmax(1)!=q.argmax(1)).sum()),final_start_changed=int((net.head(x).argmax(1)!=q.argmax(1)).sum()),
               ridge_later_changed=0,mode='diagnostic' if fold_effect else 'fixed-parent selection')
    return SimpleNamespace(optim=None,materialize=lambda:net,learned=lambda:dict(coef=coefs,fit=keep),data=stats)
def create(e,k,a,p,parents):
    r=read(oldfile(register(k)))
    if k=='E50':ctx=axis(e,k,a,p,parents,r)
    else:ctx={'T46':start,'A47':angle,'S47':angle,'W48':wake,'N49':tune,'U46':skill}[k](e,k,a,p,r)
    ctx.sources=['views110.py','late110.py','final110.py']
    return ctx
if __name__=='__main__':main(create)
