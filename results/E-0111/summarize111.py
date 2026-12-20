"""Compile outcomes from frozen E-0018 dev records; never rank/swap policies."""
from readback111 import cases
from panels111 import *
import csv
L=F/'service-diagnosis-dev-20261215/required-dev.csv'
assert digest(L)==read(prior(Z/'paired/aligned/M1.json'))['labels']
cls={v['Карта dev']:v['Условие']for v in csv.DictReader(L.read_text('utf-8-sig').splitlines(),delimiter=';')if v['Модель']=='M1'}
assert Counter(cls.values())=={'on_path':77,'detour':8}
ids={r['name']for r in lines(oldfile(DEV))}
assert len(ids)==100 and set(cls)<=ids
def paths(p):
 rides=read(p.parent/'dev/rides.json')
 out={v['name']:v for v in rides}
 assert len(rides)==100 and set(out)==ids
 return out
def metrics(p):
 rr=paths(p)
 wins=sorted(i for i,v in rr.items()if v['success'])
 return dict(weights=digest(p),path=name(p),rides=digest(p.parent/'dev/rides.json'),wins=wins,score=len(wins),
  by={key:sum(cls.get(i,'other')==key for i in wins)for key in ('on_path','detour','other')},
  failures=dict(Counter(v['status'] for v in rr.values()if not v['success'])),
  commands=sum(v['steps']for v in rr.values()),reward=sum(v['actual_return']for v in rr.values())/100)
def diff(p,q):
 x,y=paths(p),paths(q)
 u={i for i in x if x[i]['success']};v={i for i in y if y[i]['success']}
 changes={}
 for i in sorted(ids):
  z=x[i];r=y[i]
  if z['commands']==r['commands']:assert z['status']==r['status'];continue
  j=next(j for j,(b,c)in enumerate(zip(z['commands'],r['commands']))if b!=c)
  changes[i]=dict(condition=cls.get(i,'other'),first=j+1,action=[z['commands'][j],r['commands'][j]],status=[z['status'],r['status']],fuel=[z['refuels'],r['refuels']],repair=[z['repairs'],r['repairs']])
 return dict(a=len(u),b=len(v),both=len(u&v),gained=sorted(v-u),lost=sorted(u-v),same=100-len(changes),changes=changes)
def frozen_at(k,a):
 if k=='R45':return startfile(a)
 f=BR/(k+'-'+a)
 if k.startswith('ctrl'):return filesame(output(k,a,0)/'weights.pt',read(f/'closed.json')['weights'])
 b=thresholds(k)[-1]
 return filesame(output(k,a,b)/'weights.pt',read(f/'closed.json')['points'][str(b)]['weights'])
trunk=['R45','ctrlT46','T46','R46','A47','R47','S47','R48','W48','N49','RN49']
matrix=['ff','fa','af','aa','ga','oa']
flags=['f','a','g','o']
def point(k,a,s=''):return frozen_at(k,a+('_'+s if s else ''))
def sets(a):
 return {**{k:point(k,a)for k in trunk},**{'U_'+s:point('U46',a,s)for s in flags},
   **{'fold_'+s:point('ctrlE50',a,s)for s in ('a','f')},
   **{k+'_'+s:point(k,a,s)for k in ('E50','M1')for s in matrix}}
def paired(a,pp):
 pairs=[*zip(trunk,trunk[1:]),('R45','T46'),('U_f','U_a'),('U_g','U_o'),('fold_f','fold_a')]
 pairs+=[('R48','U_'+s)for s in flags]+[('RN49','fold_'+s)for s in 'af']
 for s in matrix:
  pairs+=[('fold_'+s[1],'E50_'+s),('RN49','E50_'+s),('E50_'+s,'M1_'+s),('RN49','M1_'+s)]
 for x,y in [('ff','af'),('ff','fa'),('fa','aa'),('af','aa'),('ff','aa'),('ga','oa'),('fa','ga'),('aa','oa')]:
  pairs.append(('M1_'+x,'M1_'+y))
 out={x+'__'+y:diff(pp[x],pp[y])for x,y in pairs}
 if a in ('oldg','newg'):
  for k in ['T46','R46','R48','RN49','U46','E50','M1']:
   r=pre['edges'][k]['runs'][a]['point']
   src=filesame(prior(D/r['weight_path']),r['weights'])
   for j in {'U46':['U_f','U_a','U_o'],'E50':['E50_aa'],'M1':['M1_ff','M1_aa','M1_oa']}.get(k,[k]):
    out['E0110__'+j]=diff(src,pp[j])
 else:out['archive__M1_aa']=diff(filesame(w('M1'),W['M1']['sha256']),pp['M1_aa'])
 return out
def route(a,s,records):
 selected=[k+'-'+a for k in trunk[2:]]+['U46-'+a+'_'+s[0]]+[k+'-'+a+'_'+s for k in ('E50','M1')]
 totals=Counter()
 for label in selected:
  v=records[label]
  last=v['points'][max(v['points'],key=int)]
  if 'groups'in last:totals.update(groups=last['groups'],train_commands=last['commands'],trips=last['counters']['trips'],constant=last['counters']['constant'],train_wins=last['counters']['wins'])
  else:totals.update(examples=last['examples'])
  totals.update(updates=last['updates'])
 assert (totals['groups'],totals['trips'],totals['updates'])==(85,340,906)
 return dict(totals)
def main():
 allpaths={a:sets(a)for a in arms}
 dst=X/'results'
 files={}
 def add(p):files[name(p)]=digest(p)
 records={}
 totals=Counter()
 routes={}
 for a,pp in allpaths.items():
  for lab in cases(a)+['ctrlT46-'+a,'ctrlE50-'+a+'_f','ctrlE50-'+a+'_a']:
   home=BR/lab
   rec=X/'checked'/(lab+'.json')
   v=read(rec);records[lab]=v
   for f in (rec,home/'closed.json',home/'registration.json'):add(f)
   assert v['program']==digest(X/'readback111.py') and digest(home/'closed.json')==v['end']
   if 'points' in v:
    last=v['points'][max(v['points'],key=int)]
    totals.update(runs=1,generations=v['generations'],points=len(v['points']),updates=last['updates'],commands=last.get('commands',0),groups=last.get('groups',0),examples=last.get('examples',0),dev_commands=sum(x['dev_replay']['actions']for x in v['points'].values()))
   else:totals.update(controls=1,points=1,dev_commands=v['replay']['actions'])
  routes[a]={s:route(a,s,records)for s in matrix}
  stats={k:metrics(p)for k,p in pp.items()}
  pc=paired(a,pp)
  assert pc['R45__ctrlT46']['same']==100
  files[name(dst/(a+'.json'))]=bind(dst/(a+'.json'),dict(scores=stats,deltas=pc,routes=routes[a]))
  for f in ['collected.json','selected.json','verified.json','spec.json']:add(X/'service'/a/f)
  add(X/'retention'/(a+'.json'))
  add(X/'folds'/(a+'.json'))
  for tag in ('R45','R48','RN49'):add(folder(tag,a)/'receipt.json')
  print(a,{k:r['score']for k,r in stats.items()})
 assert len(set(routes[a][s]['examples']for a in arms for s in ('oa','ga')))==1
 cross={k:diff(p,allpaths['newg'][k])for k,p in allpaths['oldg'].items()}
 files[name(dst/'old-new.json')]=bind(dst/'old-new.json',cross)
 for f in ['registered.json','matched.json','silent.json','plan.json','archive-v1/seal.json','archive-v1/manifest.json','service/archive/verified.json','service/archive/collected.json']:add(X/f)
 for p in X.glob('*.py'):add(p)
 for p in (X/'checked').glob('*.json'):add(p)
 add(X/'recheck.json')
 totals.update(dev_rides=100*totals['points'])
 bind(X/'complete.json',dict(study='E-0111',files=files,dev=digest(DEV),labels=digest(L),profile=read(I/'registration.json')['environment'],
  work=totals,per_route=routes,arms=arms,flags=dict(ff='historic U + fixed fold',fa='historic U + chosen fold',af='own U + fixed fold',aa='own U + chosen fold',ga='matched historic U + chosen fold',oa='matched own U + chosen fold')))
 print(totals)
if __name__=='__main__':main()
