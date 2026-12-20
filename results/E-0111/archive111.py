"""Seal E-0103 source archive and E-0110 budgets and states before any new rollout."""
from pathlib import Path
import hashlib,json,datetime,zipfile,sys
X=Path(__file__).resolve().parent
R=X.parent
Z=R/'E-0110'
F=R/'E-0103'
D=R.parent
A=X/'archive-v1'
def read(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def name(p):return p.relative_to(D).as_posix()
def safe(p):
 assert p.is_relative_to(D) and not any(k in name(p).lower() for k in ('owner-test','diverse','e-0020','/stage/','/val/','/held/','/probe/','/validation','maze/datasets'))
 return p
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(f,d):
 with f.open('x',encoding='utf-8') as fp:json.dump(d,fp,ensure_ascii=False,sort_keys=True)
def verify(files):
 with zipfile.ZipFile(A/'before.zip') as z:
  assert set(z.namelist())==set(files) and len(z.namelist())==len(files)
  for n,s in files.items():
   with z.open(n) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==s['sha']==sha(safe(D/n)),n
def main():
 if (A/'seal.json').exists():
  seal=read(A/'seal.json')
  assert sha(A/'manifest.json')==seal['manifest'] and sha(A/'before.zip')==seal['archive']
  verify(read(A/'manifest.json')['files'])
  print('Verified',seal);return
 A.mkdir(exist_ok=True)
 assert not any(A.iterdir())
 paths=set()
 def take(*pp):paths.update(safe(p) for p in pp)
 assert sha(Z/'complete.json')=='c574bf4e2c1d7dd877debae1bc6f8486eacde8e9c52cb3f6510feb48dbe354de'
 c=read(Z/'complete.json')
 for f,h in c['files'].items():assert sha(safe(D/f))==h;take(D/f)
 take(Z/'complete.json',Path(__file__).resolve())
 for root,f in [('archive-v1','before.zip'),('support-v1','extra.zip')]:
  s=read(Z/root/'seal.json')
  assert s['archive']==sha(Z/root/f)
  take(Z/root/f,Z/root/'seal.json')
 assert sha(Z/'archive-v1/manifest.json')==read(Z/'archive-v1/seal.json')['manifest']
 take(Z/'archive-v1/manifest.json')
 m=read(Z/'archive-v1/manifest.json')
 for n in ('secondskills48','postskills48','twotapes48','skilltapes48/close'):
  take(F/n/'registration.json',F/n/'result.json')
 for n in ('service_secondskills48','service_near48','teacher_fork_probe','service_orbit46'):
  take(F/(n+'.py'))
 take(F/'twotapes48/selected.json')
 assert sha(F/'service_secondskills48.py')==read(F/'secondskills48/registration.json')['code']
 edges={}
 for k in 'R45 T46 R46 A47 R47 S47 R48 W48 N49 RN49 U46 E50 M1'.split():
  edges[k]=dict(archive=m['roster'][k],runs={})
  for a in ('hist','oldg','newg','old','new'):
   n=k+'-'+a
   meta=c['study_runs'][n]
   home=Z/'runs'/n
   assert sha(Z/'verified'/(n+'.json'))==meta['verify']
   take(Z/'verified'/(n+'.json'))
   for folder in [home,Z/'frozen'/n]:
    for p in folder.rglob('*'):
     if p.is_file():take(p)
   reg=read(home/'registration.json')
   end=read(home/'closed.json')
   assert meta['registration']==sha(home/'registration.json')==end['registration']
   assert end['key']==meta['key'] and sha(home/'closed.json')==meta['end']
   point=c['stages'][k][a]
   assert sha(safe(D/point['weight_path']))==point['weights']
   edges[k]['runs'][a]=dict(registration=meta['registration'],seed=reg['seed'],budgets=reg['thresholds'],parents=reg['parents'],point=point,verified=meta['verify'])
 for k in ['T46','A47','S47','W48','U46','E50']:
  p=Z/'panels'/k
  take(p/'receipt.json')
  for a in ['hist','oldg','newg']:
   h=read(p/(a+'.json'))
   assert h['sha']==sha(p/(a+'.pt'))
   take(p/(a+'.json'),p/(a+'.pt'))
 files={name(p):dict(sha=sha(p),size=p.stat().st_size)for p in sorted(paths)}
 print('Archiving',len(files),sum(s['size']for s in files.values()))
 dest=A/'before.zip'
 with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as z:
  for n in files:z.write(D/n,n,compress_type=zipfile.ZIP_STORED if n.endswith('.zip') else zipfile.ZIP_DEFLATED)
 verify(files)
 write(A/'manifest.json',dict(utc=now(),scope='E-0110 R45 to M1, five histories plus E-0103 inputs and original states in nested E-0110 archive-v1/before.zip, budget tags, historical references and programs. Training and E-0018 dev only.',files=files,edges=edges))
 seal=dict(utc=now(),manifest=sha(A/'manifest.json'),archive=sha(dest),items=len(files),size=dest.stat().st_size)
 write(A/'seal.json',seal)
 print(seal)
if __name__=='__main__':main()
