from safe110 import *
import subprocess,datetime,shutil
MOUNT.mkdir(exist_ok=True)
registered=MOUNT/'registered'
registered.mkdir(exist_ok=True)
paths=set()
def take(*files):
 for f in files:
  check(f.is_file(),f)
  paths.add(f)
def some(folder, globs):
 for g in globs.split():take(*[p for p in folder.glob(g) if p.is_file()])
take(line,V,F/'train-pools.json',F/'greedy-retry/decisions/uniform-diagnostic.json',F/'phase-code-revision.json',DEV,I/'registration.json',K/'archive-v1/manifest.json',K/'seal.json',G/'generations.py',E/'cuda_profile.py',Z/'safe110.py',Z/'archive110.py')
take(filesame(K/'complete.json','d0f591f1349487de83a90cb8b1b17b28677ed198a53d0e97199e36215b19fd88'))
for folder in [F,K,R/'E-0102',R/'E-0101',R/'E-0094',D/'maze',R/'E-0095']:some(folder,'*.py')
take(R/'E-0018/policy.py',w('B12'))
for a in ARMS[1:]:
 label='S38-'+a
 take(donor('S38',a),K/'checked'/(label+'.json'))
 some(K/'runs'/label,'closed.json registration.json 2048/*')
for folder in ['elite-initialization','expanded-elite','iterated-native','service-diagonal']:
 some(F/folder,'data.json banks.json data-registration.json data/*.npz added/*.npz paired-forward/*.npz paired-reverse/*.npz shards/*.npz shards/*.json diagnosis.json traces.json')
for folder in ['window-service/positive','stuck-profile','margin44','turn-start-bank','head-bank44','head44','head-bank46','entry46/native','all46','train47','near47','start48','post48/0','skilltapes48/close','twotapes48','sequence176/eachnativefull','post176/eachnativefull']:
 some(F/folder,'result.json locations.json registration.json [0-9]*.json choices/[0-9]*.json *.npz returns.npy selected.json train.json')
take(F/'wake48/screening.json',F/'service-skills-v1/train.json')
prior=read(K/'archive-v1/manifest.json')
code=prior['code'].copy()
del code['night.py']
roster={}
for k in ['S38',*nodes]:
 q=W[k]
 row=read(filesame(register(k),q['reference_sha']))
 par=row
 for field in q['field'].split('.'):par=par[field]
 check(par==W[q['parent']]['sha256'],k)
 take(filesame(w(k),q['sha256']),register(k),filesame(d(k)/'config.json',q['config']))
 if 'arm_registration' in q:take(filesame(D/q['arm_registration'],q['arm_sha']))
 if not online(k):
  for key,val in {**row.get('code',{}),q['driver']:row['driver']}.items():
   check(code.setdefault(key,val)==val,key)
 else:
  check(row['config']['seed']==seed(k),k)
  take(filesame(V,row['config']['family_bank']),filesame(F/'greedy-retry/decisions'/row['config']['selection_file'],row['config']['selection_sha']))
 home=d(k).parent
 some(home,'state.pt groups.jsonl progress.json registration.json')
 step={}
 for loc in sorted(home.iterdir()):
  if not loc.name.isdigit() or not (loc/'weights.pt').is_file():continue
  info=read(loc/'summary.json')
  take(filesame(loc/'weights.pt',info['weights']),loc/'summary.json',loc/'config.json',loc/'dev/rides.json')
  some(loc,'fit.json dev/plan.json reward-profile.json')
  step[loc.name]=dict(weights=info['weights'],dev=info['dev'])
 for b in thresholds(k):check(str(b) in step,(k,b))
 roster[k]=dict(lineage=q,parent_sha=par,target=thresholds(k),seed=seed(k),available=step,snapshot=name(home/'state.pt') if (home/'state.pt').exists() else None)
for k,field,j in [('E50','teacher','U46'),('S47','teacher','R46'),('N49','reference','R48')]:
 check(read(register(k))[field]==W[j]['sha256'],k)
 roster[k][field]=j
print(len(paths),sum(p.stat().st_size for p in paths)//1000000,'MB',len(code),'drivers')
rev=read(F/'phase-code-revision.json')['original_commit']
for f,h in sorted(code.items()):
 check(Path(f).name==f and f.endswith('.py'),f)
 target=registered/f
 if target.exists():filesame(target,h);continue
 opts=[p.read_bytes() for p in [F/f,F/'review-20261216/before'/(f+'.txt')] if p.is_file()]
 if f in prior['code']:
  with zipfile.ZipFile(K/'archive-v1/before.zip') as z:opts.append(z.read('registered/'+f))
 if not any(sha(b)==h for b in opts):
  opts.append(subprocess.run(['git','-C',str(D),'show',rev+':results/E-0103/'+f],capture_output=True,check=True).stdout)
 matches=[v for b in opts for v in (b,b.replace(b'\r\n',b'\n'),b.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')) if sha(v)==h]
 check(matches,(f,h))
 obj(target,matches[0])
files={name(p):dict(sha=digest(p),size=p.stat().st_size) for p in sorted(paths)}
m=dict(study='E-0110',files=files,code=code,roster=roster,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='training and dev only. Selected weights only restart each edge; no optimizer from later budgets. Both candidate paths from S38 E-0109, plus local archived-parent control.')
zipname=MOUNT/'before.zip'
with zipfile.ZipFile(zipname,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 for k in files:z.write(D/k,k)
 for k in code:z.write(registered/k,'registered/'+k)
with zipfile.ZipFile(zipname) as z:
 check(len(z.namelist())==len(files)+len(code),'archive count')
 for k,v in files.items():check(sha(z.read(k))==v['sha']==digest(D/k),k)
 for k,h in code.items():check(sha(z.read('registered/'+k))==h==digest(registered/k),k)
bind(MOUNT/'manifest.json',m)
seal=dict(manifest=digest(MOUNT/'manifest.json'),archive=digest(zipname),items=len(files)+len(code),size=zipname.stat().st_size,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
bind(MOUNT/'seal.json',seal)
print(seal)
