"""Match presented rows/updates separately for paired corrections, other service actions and native protection."""
from finish111 import *
EXTRA_FLAGS={'g':'f','o':'a'}
def sizes(a):
 z=read(BR/('U46-'+a)/'registration.json')['data']
 return [z['targets']//2,z['double']-z['targets'],z['native']]
def schedule():
 ns={a+'_'+k:sizes(a+'_'+k)for a in arms for k in ('f','a')}
 caps=[min(b) for b in zip(*ns.values())]
 assert min(caps)>0
 bind(X/'matched.json',dict(archive=digest(seal111),seed=SEED,source=digest(X/'matched111.py'),sizes=ns,per_step=caps,steps=128,coordinates='paired tapes (2 steps each), remaining service steps, native steps. Permute indices once, then deterministic circular windows.'))
 return caps
def sampler(change,native,caps):
 n=len(change)
 pairs=np.flatnonzero(change).reshape(-1,2)
 plain=np.flatnonzero(~change)
 keep=n+np.arange(native)
 rng=np.random.default_rng(SEED)
 streams=[q[rng.permutation(len(q))]for q in (pairs,plain,keep)]
 def draw(j):
  return np.concatenate([q[np.arange(j*c,(j+1)*c)%len(q)].reshape(-1) for q,c in zip(streams,caps)]).astype('<i8')
 return draw
def inputs(e,a,p):
 t=e.torch
 if a.endswith('_g'):
  raw,_=cached(e,'U46',a,p)
  sample={key:v[raw['amount']==2]for key,v in raw.items()}
  z,_=cached(e,'W48',a,p)
 else:
  f=X/'service'/base(a)
  v=read(f/'verified.json')
  sample=frozen(filesame(f/'double.pt',v['data']))
  z,_=panel('R48',a,p)
 w=z['won'].bool()
 return t.cat([sample['head'],z['head'][w]]).cuda(),t.cat([sample['action'],z['action'][w]]).cuda(),sample['change'].bool().numpy(),int(w.sum())
def matched(e,k,a,p,parents):
 if k=='E50':
  c=create_end(e,k,a,p,parents)
  c.sources.append('matched111.py')
  return c
 t=e.torch
 caps=schedule()
 x,a0,change,native_count=inputs(e,a,p)
 idx=sampler(change,native_count,caps)
 ori=base(a)+'_'+EXTRA_FLAGS[a[-1]]
 ref=read(BR/('U46-'+ori)/'registration.json')
 assert digest(p)==ref['parents']['R48']['sha']
 r=read(oldfile(register('U46')))
 cols=list(range(544,627));net=model(e,p);q=net.head(x)
 gap=functions(e,'service_detour48','gap').gap
 lesson=functions(e,'service_skillorder48','params predict loss order',dict(gap=gap,INPUT=cols,PRESERVE=r['protect'],HALF=128))
 cmd=t.from_numpy(change).cuda()
 margin=(gap(q,a0)*.5).clamp(min=.005,max=.05)
 margin[:len(change)][cmd]=.025
 assert record(margin)==ref['data']['margin']
 h=net.head[0](x);loc=x[:,cols].contiguous()
 delta=t.zeros(128,83,device='cuda',requires_grad=True)
 opt=t.optim.Adam([delta],lr=r['lr'])
 stop=2*caps[0]+caps[1]
 chosen=t.arange(stop,device='cuda')<2*caps[0]
 def step(i):
  nums=idx(i)
  take=t.from_numpy(nums).cuda()
  z=dict(x=x[take],a=a0[take],h=h[take],w=net.head[2].weight,bias=net.head[2].bias,local=loc[take],target=margin[take],k=stop,plain=~chosen,masks={'all':chosen})
  return nums,*grad(t,opt,lesson.loss(z,delta,'local'),[delta])
 def result():
  m=model(e,p)
  m.head[0].weight[:,cols]+=delta.detach()
  assert t.allclose(m.head(x),lesson.predict(dict(h=h,local=loc,w=net.head[2].weight,bias=net.head[2].bias),'local',delta.detach()),atol=2e-5)
  return m
 return SimpleNamespace(optim=opt,step=step,materialize=result,learned=lambda:dict(delta=delta.detach()),sources=['matched111.py','finish111.py','rebuild111.py','panels111.py','late110.py','views110.py','final110.py'],
  data=dict(rows=stop+caps[2],total=len(x),targets=2*caps[0],double=stop,native=caps[2],margin=record(margin),matched=digest(X/'matched.json'),full_labels=digest(BR/('U46-'+ori)/'registration.json'),original=ori,lr=r['lr'],change=np.flatnonzero(change).tolist(),service_rows=len(change)))
if __name__=='__main__':
 assert __debug__
 e=runtime(setup(True))
 print('common rows',schedule(),flush=True)
 for a in ('oldg','newg','ref'):
  for flag in EXTRA_FLAGS:
   stage(e,'U46',a+'_'+flag,matched)
   for k in ('E50','M1'):stage(e,k,a+'_'+flag+'a',matched)
