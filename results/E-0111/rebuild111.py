"""Selection from verified train trajectories, plus greedy native protection panels."""
from train111 import *
import panels111,service111
def native(e,k,a,p):
 t=e.torch
 gpu=model(e,p)
 def features(e,net,views):
  cap=[]
  hook=gpu.head[0].register_forward_pre_hook(lambda module,x:cap.append(x[0].detach()))
  try:q=t.cat([gpu(*e.batch([e.encode(v)for v in views[i:i+64]],'cuda'))for i in range(0,len(views),64)])
  finally:hook.remove()
  return t.cat(cap).cpu(),q.cpu()
 with patch.object(panels111,'features_of',features):
  out,m=collect(e,k,a,p)
 x=out['head'].cuda();q=gpu.head(x)
 assert t.allclose(q,out['q'].cuda(),atol=2e-5) and t.equal(q.argmax(1).cpu(),out['action'])
 bind(folder(k,a)/'cuda.json',dict(profile=profile(t),program=digest(X/'rebuild111.py'),receipt=digest(folder(k,a)/'receipt.json'),feature=record(x),n=len(x)))
 return out,m
def result(a):
 home=X/'service'/a
 r=read(home/'collected.json')
 spec=read(filesame(home/'spec.json',r['spec']))
 assert spec['code']==digest(X/'service111.py')
 assert spec['train']==digest(oldfile(F/'service-skills-v1/train.json'))
 return home,r,spec
def each(a):
 home,r,spec=result(a)
 for f,h in sorted(r['files'].items()):
  d=json.loads(gzip.decompress(filesame(home/'groups'/f,h).read_bytes()))
  assert d['registration']==r['spec'] and d['start']==int(f[:4])
  yield from d['maps']
def options(e,a):
 maps=rows(True)
 orig=[];double=[];allcounts=Counter()
 for i,item in enumerate(each(a)):
  row=maps[i]
  assert item['task']==row['task_id']
  if item['single']:
   orig.append(dict(parent=i,task=item['task'],**item['single']))
  else:
   valid=[]
   for j,c,pool in item['two']:
    for k,d,ride in pool:
     if ride['success']:
      assert j<k and int(ride['commands'][j])==c and int(ride['commands'][k])==d and row['required']
      valid.append(dict(parent=i,task=item['task'],changes=[j,k],ride=ride))
   if valid:double.append(sorted(valid,key=lambda s:(-s['ride']['actual_return'],s['ride']['steps'])))
 assert i==999
 return maps,orig,double
def check_tapes(e,net,rr,items):
 t=e.torch
 views=[];act=[];diff=[];spans=[]
 for r in items:
  s=e.course.CourseRide(rr[r['parent']])
  start=len(act)
  seen={};conflict=False;ever=False
  for j,c in enumerate(r['ride']['commands']):
   v=s.view()
   if v in seen and seen[v]!=int(c):conflict=True
   seen[v]=int(c)
   views.append(v);act.append(int(c));diff.append(j in r['changes'])
   ever |= any('F'in line or 'R'in line for line in v.window)
   assert s.step(int(c))[1]==(j+1==r['ride']['steps'])
  assert s.record()==r['ride'] and r['ride']['success'] and .85<=r['ride']['actual_return']<=1. and r['ride']['reward']=='log-linear-exp'
  spans.append((start,len(act),conflict))
 cap=[]
 hook=net.head[0].register_forward_pre_hook(lambda module,x:cap.append(x[0].detach()))
 try:q=t.cat([net(*e.batch([e.encode(v)for v in views[j:j+64]],'cuda'))for j in range(0,len(views),64)])
 finally:hook.remove()
 x=t.cat(cap)
 action=t.tensor(act)
 mask=t.tensor(diff)
 assert t.equal(q.argmax(1).cpu()!=action,mask),int(((q.argmax(1).cpu()!=action)!=mask).sum())
 return x.cpu(),action,mask,spans
def select(e,a,p):
 t=e.torch
 home,r,spec=result(a)
 assert digest(p)==spec['parent']
 rr,orig,groups=options(e,a)
 cases=orig+[r for g in groups for r in g]
 net=model(e,p)
 with t.no_grad():
  x,act,mask,ranges=check_tapes(e,net,rr,cases)
 assert len(cases)==len(ranges)
 labels={}
 selected=[];slices=[];seen=set()
 counts=Counter()
 def candidate(idx,only):
  row=cases[idx]
  if row['parent'] in seen:return
  first,end,conflict=ranges[idx]
  if conflict:
   counts['self_conflict_'+only]+=1;return
  extra={}
  for ix in range(first,end):
   key=sha(x[ix].numpy().tobytes());cmd=int(act[ix])
   if labels.get(key,cmd)!=cmd or extra.get(key,cmd)!=cmd:
    counts['feature_conflict_'+only]+=1;return
   extra[key]=cmd
  labels.update(extra)
  if only=='double':
   seen.add(row['parent'])
   selected.append(row)
   slices.extend(range(first,end))
   counts[rr[row['parent']]['family']]+=1
  else:counts['prior']+=1
 for i in range(len(orig)):candidate(i,'prior')
 for i in range(len(orig),len(cases)):candidate(i,'double')
 assert len(seen)==len(selected)>0
 stats=dict(eligible=r['counts']['unsolved'],solved=len(groups),accepted=len(selected),prior_tapes=len(orig),rows=len(slices),both_checked=len(cases)-len(orig),by_family=counts)
 print('Selection',a,stats,flush=True)
 x,act,mask=x[slices],act[slices],mask[slices]
 assert int(mask.sum())==2*len(seen)
 if a=='archive':
  reference=read(prior(F/'twotapes48/selected.json'))['new']
  counts=r['counts']
  print('archive match',len(reference),sum(u==v for u,v in zip(selected,reference)),flush=True)
  assert selected==reference
  original=read(prior(F/'secondskills48/result.json'))['counts']['total']
  for f,g in zip(('unsolved','pivots','double_trials','double_steps','double_new','double_wins','solved'),('maps','first_choices','alternatives','commands','new_commands','wins','solved'),strict=True):
   assert counts[f]==original[g],(f,counts[f],original[g])
  assert (counts['single_trials'],counts['single_wins'],counts['native_wins'],counts['single'])==(94689,29944,228,252)
 z=dict(head=x,action=act,change=mask)
 file=home/'double.pt'
 if not file.exists():put(file,encode(z))
 assert fingerprint(z)==fingerprint(frozen(file))
 bind(home/'verified.json',dict(program=digest(X/'rebuild111.py'),actor=digest(p),collected=digest(home/'collected.json'),selection=bind(home/'selected.json',selected),data=digest(file),result=stats))
def main():
 assert __debug__
 e=runtime(setup(True))
 for a in sys.argv[1:]:
  assert a in ['archive',*arms]
  p=filesame(w('R48'),W['R48']['sha256']) if a=='archive' else parent('R48',a)
  if a!='archive':
   assert (X/'service/archive/verified.json').is_file()
   native(e,'R48',a,p)
   native(e,'RN49',a,parent('RN49',a))
  if not (X/'service'/a/'collected.json').is_file():service111.collection(e,a,p)
  select(e,a,p)
if __name__=='__main__':main()
