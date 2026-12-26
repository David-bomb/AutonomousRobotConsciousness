"""Independent local readback of E-0111 states, SHA-256, queues, budgets and trajectories."""
from finish111 import *
import verify_all110 as old
def readback(e,label):
 t=e.torch
 home=BR/label
 k,a=label.split('-')
 arm_setup(e,a)
 reg=read(home/'registration.json');end=read(home/'closed.json')
 assert digest(home/'registration.json')==end['registration'] and reg['profile']==profile(t) and reg['seed']==95002
 assert reg['thresholds']==thresholds(k) and reg['preflight']==digest(seal111)
 for n,h in reg['e111'].items():filesame(X/n,h)
 for n,h in reg.get('sources',reg.get('source')).items():
  if not (Z/n).is_file() or h!=digest(Z/n):filesame(X/n,h)
 old.chosen=parent
 old.EXTRA=(a,)
 if online(k):
  assert reg['parents']=={name(parent(W[k]['parent'],a)):digest(parent(W[k]['parent'],a))}
  d=old.verify_online(e,k,a,home,reg,end)
  ctr=d['points'][str(thresholds(k)[-1])]['counters']
  assert ctr['trips']==4*plan111['groups'][k] and d['points'][str(thresholds(k)[-1])]['updates']==2*plan111['groups'][k]
 else:
  if k=='U46' and 'matched' in reg['data']:
   from matched111 import sampler
   meta=reg['data']
   ch=np.zeros(meta['service_rows'],dtype=bool)
   ch[meta['change']]=True
   caps=read(filesame(X/'matched.json',meta['matched']))['per_step']
   ids=sampler(ch,meta['total']-len(ch),caps)
   assert reg['parents']['R48']['sha']==digest(parent('R48',a))
   prev=end['registration'];pts={}
   for b in thresholds(k):
    dest=home/str(b)
    prev,st=fit110.verify(dest,end['registration'],prev,b)
    assert prev==end['points'][str(b)]['key'] and st['step']==b
    expected=np.stack([ids(i)for i in range(b)])
    assert expected.shape==(b,meta['rows']) and expected.tobytes()==(dest/'draws.bin').read_bytes()
    assert all(len(set(row.tolist()))==len(row) for row in expected)
    assert np.isfinite(np.frombuffer((dest/'metrics.bin').read_bytes(),dtype='<f8')).all()
    pts[b]=dict(key=prev,net=fingerprint(dict(st['net'])),examples=expected.size,updates=b,draws=sha(expected.tobytes()))
   assert prev==end['key']
   d=dict(points=pts,generations=len(pts))
  else:d=old.verify_student(e,k,a,home,reg,end)
  assert d['points'][thresholds(k)[-1]]['updates']==plan111['steps'][k]
 for i,item in d['points'].items():
  p=end['points'][str(i)]
  path=filesame(output(k,a,int(i))/'weights.pt',p['weights'])
  assert item['net']==fingerprint(frozen(path)['state'])
  assert read(path.parent/'binding.json')['key']==p['key']
  if k in ('T46','R46','R47','R48','RN49','M1'):
   orig=frozen(parent(W[k]['parent'],a))['state']
   out=frozen(path)['state']
   for key in out:
    if k in ('T46','R46') and key in ('head.0.weight','head.0.bias','head.2.weight'):
     inactive=[i for i in range(128)if i not in adapt(a)]
     if key=='head.2.weight':assert t.equal(out[key][:,inactive],orig[key][:,inactive])
     else:assert t.equal(out[key][inactive],orig[key][inactive])
    elif key=='head.0.weight':
     keep={'R47':range(512,544),'R48':range(512,544),'RN49':read(oldfile(register('N49')))['columns'],'M1':[623]}[k]
     freeze=[i for i in range(627)if i not in keep]
     assert t.equal(out[key][:,freeze],orig[key][:,freeze]),label
    else:assert t.equal(out[key],orig[key]),(label,key)
  item.update(dev_replay=validate_dev(e,path,p))
 return dict(**d,program=digest(X/'verify111.py'),label=label,end=digest(home/'closed.json'),registration=digest(home/'registration.json'))
def validate_dev(e,path,p):
 t=e.torch
 net=model(e,path)
 records=read(filesame(path.parent/'dev/rides.json',p['rides']))
 plan=read(path.parent/'dev/plan.json')
 rows=e.course.assess_rows('dev')
 assert plan==dict(weights=digest(path),greedy=True,ids=[r['name']for r in rows])
 truth={r['name']:r for r in records}
 assert len(records)==len(truth)==100 and sum(x['success']for x in records)==p['dev']
 features=[];cmd=[];raw_total=0
 with t.inference_mode():
  for row in rows[::-1]:
   r=truth[row['name']]
   sim=e.course.CourseRide(e.course.enriched(row))
   seen={}
   for j,c in enumerate(r['commands']):
    v=sim.view()
    if v in seen:assert seen[v]==int(c)
    else:
     seen[v]=int(c);features.append(e.encode(v));cmd.append(int(c))
    assert sim.step(int(c))[1]==(j+1==r['steps'])
   assert sim.record()==r
   raw_total+=r['steps']
  decisions=[]
  for j in range(0,len(features),64):
   decisions.extend(net(*e.batch(features[j:j+64],'cuda')).argmax(1).tolist())
  assert decisions==cmd,(path,sum(a!=b for a,b in zip(decisions,cmd)))
 assert p['actions']==raw_total
 return dict(score=p['dev'],actions=raw_total,unique_replayed=len(features),hash=p['rides'])
def cases(a):
 return [k+'-'+a for k in ('T46','R46','A47','R47','S47','R48','W48','N49','RN49')]+['U46-'+a+'_'+s for s in ('f','a','g','o')]+[k+'-'+a+'_'+s for s in ('ff','fa','af','aa','ga','oa')for k in ('E50','M1')]
def verify(e,a):
 for label in cases(a):
  if not (BR/label/'closed.json').exists():continue
  f=X/'verified'/(label+'.json')
  if not f.exists():
   d=readback(e,label)
   bind(f,d)
   print('verified',label,flush=True)
  else:
   v=read(f)
   assert v['program']==digest(X/'verify111.py') and v['end']==digest(BR/label/'closed.json')
 for k in ('ctrlT46-'+a,'ctrlE50-'+a+'_f','ctrlE50-'+a+'_a'):
  home=BR/k;dest=X/'verified'/(k+'.json')
  if not (home/'closed.json').exists():continue
  p=read(home/'closed.json')
  assert digest(home/'registration.json')==p['registration']
  path=filesame(X/'frozen'/k/'0/weights.pt',p['weights'])
  if not dest.exists():bind(dest,dict(replay=validate_dev(e,path,p),end=digest(home/'closed.json'),program=digest(X/'verify111.py')))
if __name__=='__main__':
 assert __debug__
 e=runtime(setup(True))
 for a in sys.argv[1:] or arms:verify(e,a)
