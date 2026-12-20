"""Exact CourseRide forks on additional train only. Batched blind forward passes, no updates."""
from panels111 import *
import collections
def copyride(s):
 # Same frozen level, geometric lengths and immutable observations. Clone all mutable progress.
 o=copy.copy(s)
 o.env=copy.copy(s.env)
 o.env._memory=copy.copy(s.env._memory)
 o.seen=s.seen.copy()
 o.trace=s.trace.copy()
 o.services=s.services.copy()
 return o
def fresh(e,n,vcpu,views,cache,counts):
 t=e.torch
 new=list(dict.fromkeys(v for v in views if v not in cache))
 for j in range(0,len(new),128):
  part=new[j:j+128]
  q=n(*e.batch([e.encode(v) for v in part],'cuda')).cpu()
  gap=q.topk(2).values
  tiny=t.where(gap[:,0]-gap[:,1]<5e-5)[0]
  if len(tiny):
   inp=e.batch([e.encode(part[i])for i in tiny],'cpu')
   ref=vcpu(*inp)
   counts.update(near_tie=len(tiny),cpu_changes=int((ref.argmax(1)!=q[tiny].argmax(1)).sum()))
   q[tiny]=ref
  counts.update(features=len(q))
  for v,c,logits in zip(part,q.argmax(1).tolist(),q.numpy(),strict=True):cache[v]=(c,logits.copy())
def complete(e,n,cpu,items,cache,counts):
 active=list(items)
 while active:
  waiting=[]
  for s in active:
   while True:
    view=s.view()
    if view not in cache:waiting.append((s,view));break
    if s.step(cache[view][0])[1]:break
  if not waiting:break
  fresh(e,n,cpu,[v for s,v in waiting],cache,counts)
  active=[s for s,v in waiting if not s.step(cache[v][0])[1]]
def forks(e,rr,i,tape,cache,prefix=None):
 s=e.course.CourseRide(rr[i])
 seen=set();trials=[];live=[];qs=[]
 at=-1 if prefix is None else prefix[0]
 for j,v in enumerate(tape['commands']):
  view=s.view()
  if j>at:
   if view in seen:break
   seen.add(view)
   assert cache[view][0]==int(v)
   qs.append(cache[view][1])
   for c in range(8):
    if c==int(v):continue
    sim=copyride(s)
    if not sim.step(c)[1]:live.append(sim)
    trials.append((j,c,sim))
  assert s.step(int(v))[1]==(j+1==tape['steps'])
 assert trials and len(trials)==7*len(seen)
 return trials,live,np.stack(qs)
def choose(i,row,tape,one,q):
 if tape['success']:return {},dict(changes=[],ride=tape)
 gaps=q.max(1,keepdims=True)-q
 wins=[(j,c,t)for j,c,t in one if t['success']]
 if wins:
  j,c,t=max(wins,key=lambda el:(-float(gaps[el[0],el[1]]),float(np.float32(el[2]['actual_return'])),-el[0],-el[1]))
  return {},dict(changes=[j],ride=t)
 if not row['required']:return {},None
 options={(j,c):p for j,c,p in one if p['steps']>j+1}
 def rank(k):return (float(gaps[k]),*k)
 def site(k):
  p=options[k]
  return (-(int(p['refuels']>0)+int(p['repairs']>0)),*rank(k))
 chosen={}
 for label,valid in [('first',[k for k in options if k[0]==0]),('later',[k for k in options if k[0]>0])]:
  if valid:chosen[label]=min(valid,key=rank)
 if options:
  chosen['visit']=min(options,key=site)
  chosen['sample']=random.Random(f"E103-secondskills48/{SEED}/{i}").choice(sorted(options))
 return chosen,None
def group(e,n,cpu,rr,ids):
 counts=Counter()
 cache={}
 sims={i:e.course.CourseRide(rr[i])for i in ids}
 complete(e,n,cpu,sims.values(),cache,counts)
 tapes={i:s.record()for i,s in sims.items()}
 jobs={};live=[]
 for i in ids:
  trials,moving,q=forks(e,rr,i,tapes[i],cache)
  live+=moving;jobs[i]=trials,q
 complete(e,n,cpu,live,cache,counts)
 outputs={};work={};live=[]
 for i in ids:
  trials,q=jobs[i]
  one=[(j,c,s.record())for j,c,s in trials]
  pivots,single=choose(i,rr[i],tapes[i],one,q)
  lookup={(j,c):rec for j,c,rec in one}
  outputs[i]=dict(task=rr[i]['task_id'],base=tapes[i],one=one,pivots=pivots,single=single,two=[])
  for j,c in sorted(set(pivots.values())):
   trials,moving,_=forks(e,rr,i,lookup[j,c],cache,(j,c))
   live+=moving;work[i,j,c]=trials
 complete(e,n,cpu,live,cache,counts)
 for (i,j,c),trials in work.items():
  outputs[i]['two'].append((j,c,[(k,d,s.record())for k,d,s in trials]))
 return dict(counts=dict(counts),maps=list(outputs.values()))
def collection(e,a,p):
 t=e.torch
 root=X/'service'/a
 rr=rows(True)
 net=model(e,p)
 cpu=model(e,p,'cpu')
 tag=bind(root/'spec.json',dict(archive=digest(seal111),plan=digest(X/'plan.json'),seed=SEED,train=digest(oldfile(F/'service-skills-v1/train.json')),parent=digest(p),source=name(p),code=digest(X/'service111.py'),panels=digest(X/'panels111.py'),profile=profile(t),limit=1000))
 stats=Counter();files={}
 with t.inference_mode():
  for j in range(0,1000,20):
   fn=root/'groups'/('%04d.json.gz'%j)
   stamp=fn.with_suffix('.sha')
   if stamp.exists():filesame(fn,stamp.read_text('ascii'))
   else:
    rec=group(e,net,cpu,rr,list(range(j,j+20)))
    rec.update(registration=tag,start=j)
    key=obj(fn,gzip.compress(pack(rec),compresslevel=2,mtime=0))
    obj(stamp,key.encode())
   rec=json.loads(gzip.decompress(fn.read_bytes()))
   files[fn.name]=digest(fn)
   assert (rec['registration'],rec['start'])==(tag,j)
   stats.update(rec['counts'])
   for i,z in enumerate(rec['maps'],j):
    assert z['task']==rr[i]['task_id'] and len(z['one'])%7==0
    stats.update(maps=1,native_steps=z['base']['steps'],native_wins=z['base']['success'],single=int(bool(z['single'] and z['single']['changes'])),
      unsolved=int(not z['single'] and bool(rr[i]['required'])),pivots=len(z['two']),single_trials=len(z['one']),
      single_wins=sum(o['success']for _,_,o in z['one']),single_steps=sum(o['steps']for _,_,o in z['one']),single_new=sum(o['steps']-k for k,_,o in z['one']))
    alt=[(k,o)for _,_,part in z['two']for k,_,o in part]
    stats.update(double_trials=len(alt),double_wins=sum(o['success']for k,o in alt),double_steps=sum(o['steps']for k,o in alt),double_new=sum(o['steps']-k for k,o in alt),solved=int(any(o['success']for k,o in alt)))
   if not j%100 or j==980:print(a,j+20,stats['native_wins'],stats['single'],stats['solved'],stats['features'],round(time.monotonic(),1),flush=True)
 assert stats['maps']==1000
 bind(root/'collected.json',dict(spec=tag,files=files,counts=stats))
 print(a,stats,flush=True)
if __name__=='__main__':
 assert __debug__
 from train111 import parent
 e=runtime(setup(True))
 for a in sys.argv[1:]:
  assert a in ['archive',*arms]
  p=filesame(w('R48'),W['R48']['sha256']) if a=='archive' else parent('R48',a)
  collection(e,a,p)
