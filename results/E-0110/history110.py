from safe110 import *
import random,datetime
class Saved:pass
def oldstate(p):
 import torch
 names=torch.serialization.get_unsafe_globals_in_checkpoint(p)
 classes=[s for s in names if s not in ("random.Random","builtins.set")]
 check(all(s in ("retry_course.RetrySchedule",) for s in classes),str(names))
 with torch.serialization.safe_globals([random.Random,set]+[(Saved,s) for s in classes]):return frozen(p)
def extra():
 folder=Z/'support-v1'
 folder.mkdir(exist_ok=True)
 files=[F/'greedy-retry/candidates.json',F/'registration.json']
 for p in (K/'archive-v1/manifest.json',):
  for key in read(p)['files']:
   if key.endswith('.py') and key not in mount()['files'] and '/E-00' in key:files.append(D/key)
 files.extend((F/'review-20261216/before'/(x+'.txt')) for x in ('night.py',) if (F/'review-20261216/before'/(x+'.txt')).is_file())
 data={name(p):digest(p) for p in files}
 z=folder/'extra.zip'
 if not z.exists():
  with zipfile.ZipFile(z,'x',compression=zipfile.ZIP_DEFLATED) as a:
   for p in files:a.write(p,name(p))
 with zipfile.ZipFile(z) as a:
  for k,h in data.items():check(sha(a.read(k))==h,k)
 bind(folder/'seal.json',dict(archive=digest(z),files=data))
def history():
 torch=setup()
 m=mount()
 out={}
 for k,r in m['roster'].items():
  snap=r['snapshot']
  if not snap:out[k]=dict(snapshot=None);continue
  p=oldfile(D/snap)
  h=oldstate(p)
  if online(k):
   tape=oldfile(p.parent/'groups.jsonl').read_bytes().splitlines(keepends=True)
   rec=read(d(k)/'summary.json')
   n=rec['groups']
   check(all(json.loads(tape[n-1])[a]==rec[a] for a in ('commands','updates')) and rec['commands']==W[k]['commands'],k)
   step=next(int(b) for b in r['available'] if read(orig(k,b)/'summary.json')['commands']==h['commands'])
   check(h['tape']==sum(map(len,tape)) and h['groups']==len(tape),k)
   extra=dict(prefix=sha(b''.join(tape[:n])),groups=n,updates=rec['updates'],commands=rec['commands'])
  else:
   step=h.get('step',h.get('n'))
   extra={}
  if 'net' in h:
   t=frozen(oldfile(orig(k,step)/'weights.pt'))['state']
   check(all(torch.equal(v,t[a]) for a,v in h['net'].items()),k)
  adam=h.get('adam',h.get('optim'))
  out[k]=dict(snapshot=digest(p),saved_budget=step,selected=r['target'][-1],fields=list(h),optimizer=fingerprint(adam),rng={a:fingerprint(h[a])for a in ('cpu','cuda','rng')if a in h},**extra)
  print(k,step,r['target'][-1])
 bind(Z/'history.json',out)
if __name__=='__main__':extra();history()
