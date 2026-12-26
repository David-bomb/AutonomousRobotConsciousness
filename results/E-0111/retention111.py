"""Measure label retention on each policy's own training traces. Not a fresh rollout."""
from finish111 import *
def calculate(e,a):
 t=e.torch
 f=X/'service'/a
 r=read(f/'verified.json')
 sel=read(filesame(f/'selected.json',r['selection']))
 z=frozen(filesame(f/'double.pt',r['data']))
 p=parent('R48',a)
 w,m=panel('R48',a,p)
 assert digest(p)==r['actor']
 won=w['won'].bool()
 mask=z['change'].cuda()
 n=len(mask)
 x=t.cat([z['head'],w['head'][won]]).cuda()
 act=t.cat([z['action'],w['action'][won]]).cuda()
 native=w['index'][won]
 idx=np.array([i for i,v in enumerate(sel)for _ in range(v['ride']['steps'])])
 assert len(idx)==n
 out={}
 filepaths={'R48':p,'RN49':parent('RN49',a)}
 filepaths.update({'U46_'+k:parent('U46',a+'_'+k)for k in 'fago' if (BR/('U46-'+a+'_'+k)/'closed.json').exists()})
 filepaths.update({'M1_'+k:parent('M1',a+'_'+k)for k in ['ff','fa','af','aa','ga','oa']if (BR/('M1-'+a+'_'+k)/'closed.json').exists()})
 for key,path in filepaths.items():
  net=model(e,path)
  ref=model(e,p)
  assert all(t.equal(ref.state_dict()[k],v)for k,v in net.state_dict().items()if k.startswith('layers.'))
  different=net.head(x).argmax(1)!=act
  two=different[:n][mask].reshape(-1,2)
  exact=np.setdiff1d(np.arange(len(sel)),idx[different[:n].cpu().numpy()])
  s=dict(weights=digest(path),correct=int((~two).sum()),first=int((~two[:,0]).sum()),second=int((~two[:,1]).sum()),both=int((~two).all(1).sum()),
   exact=len(exact),exact_ids=[sel[i]['parent']for i in exact],other_changed=int(different[:n][~mask].sum()),protected_changed=int(different[n:].sum()),affected_tapes=int(native[different[n:].cpu()].unique().numel()))
  out[key]=s
 assert out['R48']['correct']==out['R48']['protected_changed']==out['R48']['other_changed']==0
 result=dict(code=digest(X/'retention111.py'),sample=digest(f/'verified.json'),targets=int(mask.sum()),tapes=len(sel),plain=int((~mask).sum()),native=len(native),native_tapes=m['wins'],measured=out)
 print(a,result['targets'],len(native),[(k,v['correct'],v['exact'],v['affected_tapes'])for k,v in out.items()],flush=True)
 if len(out)==12:bind(X/'retention'/(a+'.json'),result)
if __name__=='__main__':
 assert __debug__
 e=runtime(setup(True))
 for a in sys.argv[1:] or arms:calculate(e,a)
