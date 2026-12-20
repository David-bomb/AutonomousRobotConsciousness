"""Fixed 3 by 2 by 2 comparison on dev. No best-model selection or closed data."""
from finish111 import *
def verify_inputs():
 assert __debug__ and sys.flags.optimize==0
 assert digest(X/'archive-v1/manifest.json')==read(seal111)['manifest']
 c=read(prior(Z/'complete.json'))
 assert read(X/'silent.json')['code']==digest(X/'panels111.py')
 for f,h in c['files'].items():filesame(D/f,h)
 for f,h in mount()['code'].items():filesame(MOUNT/'registered'/f,h)
 for f,v in mount()['files'].items():
  if f.endswith('.py'):filesame(D/f,v['sha'])
 assert read(X/'service/archive/verified.json')['result']['accepted']==146
 assert read(X/'service/archive/selected.json')==read(prior(F/'twotapes48/selected.json'))['new']
 for p in (V,DEV,F/'train-pools.json',F/'service-skills-v1/train.json'):oldfile(p)
 bind(X/'registered.json',dict(archive=read(seal111),plan=digest(X/'plan.json'),roles=arms,units=digest(X/'silent.json'),methods=code111('train111.py','panels111.py','rebuild111.py','service111.py','finish111.py','series111.py'),parents={a:digest(startfile(a))for a in arms},control=digest(X/'service/archive/verified.json')))
def run():
 verify_inputs()
 e=runtime(setup(True))
 for a in sys.argv[1:] or ['oldg','newg','ref']:
  assert a in arms
  print('Begin',a,flush=True)
  for k in ('T46','R46','A47','R47','S47','R48','W48','N49','RN49'):stage(e,k,a)
  p=parent('R48',a)
  native(e,'R48',a,p)
  native(e,'RN49',a,parent('RN49',a))
  if not (X/'service'/a/'collected.json').is_file():service111.collection(e,a,p)
  select(e,a,p)
  finish(e,a)
  print('Done',a,flush=True)
if __name__=='__main__':run()
