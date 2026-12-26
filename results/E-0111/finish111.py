"""E-0111 fixed versus policy-specific U46 labels and E50 unit selection."""
from rebuild111 import *
def teach(e,a,p,r):
 t=e.torch
 if a.endswith('_f'):
  ctx=skill(e,'U46',a,p,r)
  ctx.data.update(training='historical fixed labels. Diagnostic only',pairs=146)
  return ctx
 home=X/'service'/base(a)
 v=read(home/'verified.json')
 assert v['actor']==digest(p) and v['program']==digest(X/'rebuild111.py')
 sample=frozen(filesame(home/'double.pt',v['data']))
 z,meta=panel('R48',a,p)
 won=z['won'].bool()
 net=model(e,p)
 x=t.cat([sample['head'],z['head'][won]]).cuda()
 cmd=t.cat([sample['action'],z['action'][won]]).cuda()
 change=sample['change'].cuda()
 n=len(change)
 q=net.head(x)
 assert t.equal(q.argmax(1)!=cmd,t.cat([change,t.zeros(int(won.sum()),dtype=t.bool,device='cuda')]))
 gap=functions(e,'service_detour48','gap').gap
 cols=list(range(544,627))
 lesson=functions(e,'service_skillorder48','params predict loss order',dict(gap=gap,INPUT=cols,PRESERVE=r['protect'],HALF=128))
 assert int(change.sum())==2*v['result']['accepted'] and all(lesson.order('reverse',s)==1 for s in range(128))
 margin=(gap(q,cmd)*.5).clamp(min=.005,max=.05)
 margin[:n][change]=.025
 u=dict(x=x,a=cmd,h=net.head[0](x),w=net.head[2].weight,bias=net.head[2].bias,q=q,local=x[:,cols].contiguous(),target=margin,k=n,
        plain=~change,masks={'all':change},changes=change)
 delta=lesson.params(u,'local').requires_grad_(True)
 opt=t.optim.Adam([delta],lr=r['lr'])
 ids=np.arange(len(x),dtype='<i8')
 def step(i):return ids,*grad(t,opt,lesson.loss(u,delta,'local'),[delta])
 def materialize():
  out=model(e,p)
  out.head[0].weight[:,cols]+=delta.detach()
  assert t.allclose(out.head(x),lesson.predict(u,'local',delta.detach()),atol=2e-5)
  return out
 return SimpleNamespace(optim=opt,step=step,materialize=materialize,learned=lambda:dict(delta=delta.detach()),
   data=dict(panel=digest(home/'verified.json'),protected=meta,rows=len(x),lr=r['lr'],double=n,targets=int(change.sum()),native=int(won.sum()),margin=record(margin),
             changed_mask_mismatch=0,protected_mismatch=0,recorded_change_already_correct=0,pairs=v['result']['accepted'],training='own double-change and native protection'))
def compress(e,net,units,excluded):
 if len(units)==16:
  return functions(e,'service_linear48','collapse',dict(UNITS=excluded,OFFSET=4.)).collapse(net,units)
 assert len(units)>=9 and not set(units)&set(excluded)
 first,last=net.head[0],net.head[2]
 out=last.weight[:,units].double()
 m=out@first.weight[units].double()
 b=out@first.bias[units].double()+4.
 first.weight[units[:8]]=m.float()
 first.bias[units[:8]]=b.float()
 first.weight[units[8:]]=0.
 first.bias[units[8:]]=0.
 last.weight[:,units]=0.
 last.weight[:,units[:8]]=e.torch.eye(8,device='cuda')
 last.bias-=4.
 return units[8:]
def folded(e,p,f):
 net=model(e,p)
 if f['kind']=='direct':
  spare=f['spare']
  net.head[0].weight[spare]=0
  net.head[0].bias[spare]=0
  net.head[2].weight[:,spare]=0
 else:spare=compress(e,net,f['take'],f['exclude'])
 return net,spare
def select_fold(e,a):
 t=e.torch
 p=parent('RN49',a)
 z,m=panel('RN49',a,p)
 net=model(e,p)
 x=z['head'].cuda()
 first=z['step'].cuda()==0
 h=net.head[0](x);q=net.head(x);actions=q.argmax(1)
 assert t.equal(actions.cpu(),z['action']) and first.sum()==960
 hits=(h>0).sum(0).tolist()
 exclude=adapt(a)
 order=sorted([u for u in range(len(hits)) if u not in exclude and hits[u]>=.85*len(x)],key=lambda u:(-hits[u],u))
 trace=[];use=[];current=q
 for u in order:
  if len(use)>=16:break
  estimate=current+h[:,u,None].clamp(max=0)*net.head[2].weight[:,u]
  diff=int((estimate.argmax(1)!=actions).sum())
  trace.append(dict(unit=u,positive=hits[u],changes=diff))
  if not diff:use.append(u);current=estimate
 def stats(s):
  n,sp=folded(e,p,s)
  after=n.head(x)
  start=int((after[first].argmax(1)!=actions[first]).sum())
  later=int((after[~first].argmax(1)!=actions[~first]).sum())
  return dict(**s,spare=sp,first=start,later=later,total=len(x),maximum=float((q-after).abs().max()))
 fixed=stats(dict(kind='original',take=read(oldfile(register('E50')))['units'],exclude=exclude))
 picked=None
 for size in range(len(use),8,-1):
  candidate=stats(dict(kind='train',take=use[:size],exclude=exclude))
  if not candidate['first']+candidate['later']:picked=candidate;break
 if not picked:
  inactive=[u for u,v in enumerate(hits) if not v and u not in exclude]
  if inactive:picked=stats(dict(kind='direct',take=[],spare=inactive[:1],exclude=exclude))
 dest=X/'folds'/(a+'.json')
 bind(dest,dict(program=digest(X/'finish111.py'),parent=digest(p),panel=m,hits=hits,search=trace,f=fixed,a=picked))
 if not picked or picked['first']+picked['later']:raise RuntimeError('No verified neutral fold '+a)
 print('Compression',a,'fixed',fixed['first'],fixed['later'],'selected',picked['take'],flush=True)
 for flag,rec in [('f',fixed),('a',picked)]:
  ctrl(e,'E50',a+'_'+flag,folded(e,p,rec)[0],p,dict(fold=digest(dest),rule=flag))
def east(e,a,p,teacher,r):
 t=e.torch
 path=X/'folds'/(base(a)+'.json')
 item=read(path)
 assert digest(p)==item['parent'] and item['program']==digest(X/'finish111.py')
 rule=item[a[-1]]
 net,sp=folded(e,p,rule)
 actor=model(e,p);teacher_model=model(e,teacher)
 assert all(t.equal(v,teacher_model.state_dict()[k])for k,v in actor.state_dict().items()if k!='head.0.weight')
 z,m=panel('RN49',a,p)
 x=z['head'][z['step']==0].cuda()
 later=z['head'][z['step']!=0].cuda()
 assert len(x)==960 and (later[:,623]==0).all() and (x[:,623]==1).all()
 keep=(t.arange(960)%5!=0).cuda()
 q=actor.head(x);target=teacher_model.head(x)
 cols=list(range(544,615))
 ridge=functions(e,'service_startdelta49','ridge center',dict(RIDGE=r['ridge']))
 axis=functions(e,'service_axisstart49','contrasts install',dict(GROUPS={'east':[1]}))
 coef=axis.contrasts(ridge.ridge(x[keep][:,cols],ridge.center(target[keep]-q[keep])))
 after_fold=net.head(later)
 assert int((after_fold.argmax(1)!=actor.head(later).argmax(1)).sum())==rule['later']
 assert int((net.head(x).argmax(1)!=q.argmax(1)).sum())==rule['first']
 u=sp[1] if len(sp)>1 else sp[0]
 f=net.head[0];b=1+coef[:,1].abs().sum()
 f.weight[u,cols]=coef[:,1];f.weight[u,623]=b;f.bias[u]=-b
 axis.install(net,[None,u],'east',1.)
 assert t.equal(after_fold,net.head(later)) and not net.head[0](later)[:,u].relu().any()
 stats=dict(panel=m,rows=960,later=len(later),fit=int(keep.sum()),columns=cols,coef=record(coef),selection='east128',teacher=record(target),
  teacher_decisions=int((q.argmax(1)!=target.argmax(1)).sum()),fold_later_changed=rule['later'],fold_start_changed=rule['first'],
  final_start_changed=int((net.head(x).argmax(1)!=q.argmax(1)).sum()),ridge_later_changed=0,unit=u,fold=digest(path),kind=rule['kind'])
 return SimpleNamespace(optim=None,materialize=lambda:net,learned=lambda:dict(coef=coef,fit=keep),data=stats)
def create_end(e,k,a,p,parents):
 r=read(oldfile(register(k)))
 assert k in ('U46','E50')
 ctx=teach(e,a,p,r) if k=='U46' else east(e,a,p,parents['U46'],r)
 ctx.sources=['views110.py','late110.py','final110.py','panels111.py','service111.py','rebuild111.py','finish111.py']
 return ctx
def finish(e,a):
 assert (X/'service'/a/'verified.json').is_file()
 select_fold(e,a)
 for suffix in ('f','a'):stage(e,'U46',a+'_'+suffix,create_end)
 for suffix in ('ff','fa','af','aa'):
  for k in ('E50','M1'):stage(e,k,a+'_'+suffix,create_end)
if __name__=='__main__':
 assert __debug__
 e=runtime(setup(True))
 for a in sys.argv[1:] or arms:finish(e,a)
