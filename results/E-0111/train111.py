"""E-0111 fixed-budget parent propagation, using E-0110 CUDA and storage checks."""
from panels111 import *
import late110,final110,align110
def parent(k,a):
 if k=='R45':return startfile(a)
 which=a if k in ('E50','M1') else base(a)+'_'+a.split('_')[1][0] if k=='U46' else base(a)
 b=str(thresholds(k)[-1])
 dest=BR/(k+'-'+which)
 reg=read(dest/'registration.json')
 done=read(dest/'closed.json')
 assert done['registration']==digest(dest/'registration.json')
 end=done['points'][b]
 f=output(k,which)/'weights.pt'
 assert read(f.parent/'binding.json')['key']==end['key']==done['key']
 return filesame(f,end['weights'])
def cached(e,k,a,p):
 x,meta=previous(k,a)
 t=e.torch
 assert fingerprint({n:q for n,q in frozen(p)['state'].items() if n.startswith('layers.')})==meta['trunk']
 z=tx(t,data(k));assert x.shape==z['head'].shape and t.equal(x[:,544:],z['head'][:,544:])
 z['head']=x
 return z,meta
def adapt(a):
 r=read(X/'silent.json')
 assert r['plan']==digest(X/'plan.json') and r['code']==digest(X/'panels111.py') and r['cases'][base(a)]['parent']==digest(startfile(a))
 return r['cases'][base(a)]['units']
def slots(a):
 old=read(oldfile(register('T46')))['units']
 used=read(oldfile(register('N49')))['units']
 arr=adapt(a)
 out=[arr[old.index(u)] for u in used]
 assert len(out)==len(set(out))==7
 return out
def update_masks(e,a):
 def restrict(tag,net):
  if tag=='R46':
   functions(e,'service_head_training','limited',dict(UNITS=adapt(a))).limited(net)
  else:original(tag,net)
 return restrict
original=online110.restrict
def ctrl(e,k,a,net,p,data):
 label='ctrl'+k+'-'+a
 home=BR/label
 reg=bind(home/'registration.json',dict(k=k,a=a,initial=digest(p),preflight=digest(seal111),details=data,profile=profile(e.torch),seed=SEED))
 if (home/'closed.json').exists():
  out=read(home/'closed.json')
  assert out['registration']==reg
  filesame(output('ctrl'+k,a,0)/'weights.pt',out['weights'])
  return
 val=dev(e.torch,e.course,net,label,0,home,reg,dict(updates=0))
 net.eval()
 bind(home/'closed.json',dict(**val,registration=reg))
 print('control',k,a,val['dev'],flush=True)
def early(e,k,a,p,parents):
 t=e.torch
 r=read(oldfile(register(k)))
 units=adapt(a)
 if k=='T46':
  r['units']=units
  ctx=start(e,k,a,p,r)
  x=previous('T46',a)[0]
  z=panel('R45',a,p)[0]
  m=ctx.materialize()
  orig=model(e,p)
  for inputs in (x,z['head']):
   v=inputs.cuda()
   assert (orig.head[0](v)[:,units]<=0).all() and t.equal(m.head(v),orig.head(v))
  ctx.data.update(units=units,selection=digest(X/'silent.json'),native=record(z['head']))
  ctrl(e,k,a,m,p,ctx.data)
 elif k in ['A47','S47']:ctx=angle(e,k,a,p,r)
 elif k=='W48':
  z,meta=cached(e,k,a,p)
  net=model(e,p)
  x=z['head'].cuda()
  h=net.head[0](x)[:,units]
  assert not (h[x[:,623]==0]>0).any()
  opts=functions(e,'service_wake48','candidates set_weights',dict(UNITS=units,GROUPS=r['groups'],RATES=r['rates']))
  choices=opts.candidates(dict(idx=z['index'].cuda(),prev=x[:,615:623],h=h),'all')
  cfg=read(oldfile(d(k)/'config.json'))['synthesis']
  keep=[next(c for c in choices if (c['j'],c['rate'])==(o['j'],o['rate']))for o in cfg]
  assert [v['unit']for v in keep]==slots(a)
  opts.set_weights(net,keep)
  ctx=SimpleNamespace(optim=None,materialize=lambda:net,data=dict(panel=meta,rows=len(x),choices=keep,units=units))
 elif k=='N49':
  r['units']=slots(a)
  ctx=tune(e,k,a,p,r)
  ctx.data['units']=r['units']
 else:raise ValueError(k)
 ctx.sources=['views110.py','late110.py','final110.py','panels111.py']
 return ctx
def arm_setup(e,a):
 online110.donor=fit110.donor=parent
 online110.restrict=update_masks(e,a)
 late110.load=final110.load=cached
def stage(e,k,a,handler=early):
 arm_setup(e,a)
 if (BR/(k+'-'+a)/'closed.json').exists():
  parent(k,a)
  return
 if online(k):
  e.torch.manual_seed(SEED)
  random.seed(SEED)
  np.random.seed(SEED)
  assert group_targets(k)==[plan111['groups'][k]]
  online_groups(e,k,a)
 else:
  assert thresholds(k)[-1]==plan111['steps'][k]
  fit(e,k,a,handler)
def main():
 assert __debug__
 e=runtime(setup(True))
 for a in sys.argv[1:] or arms:
  assert a in arms
  for k in ('T46','R46','A47','R47','S47','R48','W48','N49','RN49'):stage(e,k,a)
if __name__=='__main__':main()
