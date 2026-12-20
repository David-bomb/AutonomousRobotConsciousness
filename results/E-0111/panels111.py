"""Regenerate greedy training trajectories and measure pre-activation on each parent's own data."""
import safe110
from align110 import *
import gzip
plan111=read(X/'plan.json')
arms=list(plan111['arms'])
def base(a):return a.split('_')[0]
def prev(a):return 'hist' if base(a)=='ref' else base(a)
def startfile(a):
 if base(a)=='ref':return filesame(w('R45'),W['R45']['sha256'])
 item=pre['edges']['R45']['runs'][base(a)]['point']
 return filesame(prior(D/item['weight_path']),item['weights'])
def folder(k,a):return X/'panels'/(k+'-'+base(a))
def previous(k,a):
 f=Z/'panels'/k
 role=prev(a)
 rec=read(prior(f/(role+'.json')))
 p=filesame(prior(f/(role+'.pt')),rec['sha'])
 return frozen(p),rec
def rows(service=False):
 v=rows_of('U46' if service else 'R45')
 assert len(v)==len(set(r['task_id']for r in v))==(1000 if service else 960)
 assert all('train' in r['name'] for r in v)
 return v
def features_of(e,net,views):
 t=e.torch
 cap=[]
 h=net.head[0].register_forward_pre_hook(lambda module,x:cap.append(x[0].detach()))
 try:q=t.cat([net(*e.batch([e.encode(v) for v in views[i:i+32]],'cpu'))for i in range(0,len(views),32)])
 finally:h.remove()
 return t.cat(cap),q
def play(e,net,rr):
 sims=[e.course.CourseRide(r)for r in rr]
 known=[{}for _ in rr]
 data=[[]for _ in rr]
 active=list(range(len(rr)))
 while active:
  waiting=[]
  for i in active:
   sim=sims[i]
   while True:
    view=sim.view()
    if view not in known[i]:
     waiting.append((i,view));break
    if sim.step(known[i][view])[1]:break
  if not waiting:break
  inputs,q=features_of(e,net,[v for i,v in waiting])
  active=[]
  for (i,v),x,qrow in zip(waiting,inputs,q,strict=True):
   act=int(qrow.argmax())
   assert len(sims[i].trace)==len(data[i])
   known[i][v]=act
   data[i].append((x,qrow,act))
   if not sims[i].step(act)[1]:active.append(i)
 return [s.record()for s in sims],data
def collect(e,k,a,p):
 t=e.torch
 home=folder(k,a)
 if (home/'receipt.json').exists():return panel(k,a,p)
 rr=rows()
 net=model(e,p,'cpu')
 tapes=[];per=[]
 with t.inference_mode():
  for j in range(0,960,96):
   part,values=play(e,net,rr[j:j+96])
   tapes.extend(part);per.extend(values)
  x=t.stack([r[0]for u in per for r in u])
  y=t.stack([r[1]for u in per for r in u])
  idx=t.repeat_interleave(t.arange(960),t.tensor(list(map(len,per))))
  step=t.tensor([j for u in per for j in range(len(u))])
  action=y.argmax(1)
  won=t.tensor([f['success']for f in tapes])[idx]
  assert t.equal(x[:,623]>0,step==0)
  assert all(not f['success'] or len(u)==f['steps']for u,f in zip(per,tapes,strict=True))
  assert t.equal(net.head(x).argmax(1),action)
  z=dict(head=x,q=y,action=action,index=idx,step=step,won=won)
  file=home/'data.pt'
  if not file.exists():put(file,encode(z))
  assert fingerprint(frozen(file))==fingerprint(z)
  meta=dict(program=digest(X/'panels111.py'),parent=digest(p),bank=digest(oldfile(V)),tapes=bind(home/'tapes.json',tapes),data=digest(file),rows=len(x),wins=sum(u['success']for u in tapes),commands=sum(u['steps']for u in tapes))
  bind(home/'receipt.json',meta)
 print(k,a,meta['wins'],meta['rows'],meta['commands'],flush=True)
 return panel(k,a,p)
def panel(k,a,p):
 home=folder(k,a)
 rec=read(home/'receipt.json')
 assert rec['parent']==digest(p) and rec['bank']==digest(oldfile(V)) and rec['program']==digest(X/'panels111.py')
 filesame(home/'tapes.json',rec['tapes'])
 return frozen(filesame(home/'data.pt',rec['data'])),rec
def silent(e):
 t=e.torch
 cases={}
 for a in arms:
  p=startfile(a)
  z,r=collect(e,'R45',a,p)
  net=model(e,p)
  by={}
  for k in ['R45','T46','A47','S47','W48','U46','E50']:
   x=z['head'] if k=='R45' else previous(k,a)[0]
   hits=(net.head[0](x.cuda())>0).sum(0).tolist()
   by[k]=dict(features=record(x),hits=hits,n=len(x))
  units=[i for i in range(128)if all(d['hits'][i]==0 for d in by.values())]
  cases[a]=dict(parent=digest(p),source=name(p),profiles=by,all_silent=units)
 count=min(16,*[len(v['all_silent'])for v in cases.values()])
 assert count>=12
 for a,v in cases.items():
  v['units']=v['all_silent'][:count]
  print(a,'chosen',v['units'],flush=True)
 bind(X/'silent.json',dict(archive=digest(seal111),plan=digest(X/'plan.json'),code=digest(X/'panels111.py'),cases=cases,count=count))
if __name__=='__main__':
 assert __debug__
 e=runtime(setup(True))
 silent(e)
