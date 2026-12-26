"""M-09. Pair original route and state visitation; no further inference or learning."""
from scope112 import *
import collections
PROOF=X/'checks/late-views'/digest(X/'liveviews112.py')[:10]
dest=X/'checks/route-switch'/digest(Path(__file__))[:10]
def run():
    data=[]
    for k in ('W48','continuations'):
        p=PROOF/k;info=read(p/'verified.json')
        require(info['registration']==digest(p/'registration.json'),'signature')
        f=p/'hist/trips.json'
        require(digest(f)==info['detail']['trip'],'actions')
        data.append(read(f))
    require(len(data[0])==960 and len(set(a['name']for a in data[0]))==960,'native')
    rows=[]; by_family=collections.defaultdict(collections.Counter)
    c=collections.Counter();freq=collections.Counter()
    for l,r in zip(*data,strict=True):
        require(all(l[k]==r[k]for k in ('name','family','geometry','shortest')) and 'train'in l['name'],'map')
        t=next((i for i,(a,b)in enumerate(zip(l['commands'],r['commands']),1)if a!=b),None)
        require(t or l==r,'different result for a matched history')
        effect=('common' if r['success']else'lost') if l['success']else('gained' if r['success']else'neither')
        stage='same'if not t else'first'if t==1 else'later'
        if t:freq[t]+=1
        z=dict.fromkeys(('maps',effect,stage),1)
        z.update(old_steps=l['steps'],new_steps=r['steps'],old_bumps=l['bumps'],new_bumps=r['bumps'])
        by_family[l['family']].update(z);c.update(z)
        rows.append(dict(map=l['name'],first_change=t,effect=effect,terminations=[l['status'],r['status']],
                 services=[l['services'],r['services']],first_actions=[l['commands'][0],r['commands'][0]]))
    before=[read(PROOF/k/'verified.json')['detail']for k in ('W48','continuations')]
    require(c['common']+c['lost']==before[0]['wins'] and c['common']+c['gained']==before[1]['wins'],'totals')
    key=save(dest/'maps.json',rows)
    save(dest/'verified.json',dict(inputs=before,scope='paired greedy on 960 training maps. No parameter update.',maps=key,totals=c,by_family=by_family,first=freq))
    print(name(dest),c)
if __name__=='__main__':run()
