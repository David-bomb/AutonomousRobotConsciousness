from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
import hashlib
from common import HERE,read,write,env,step,q9,Status,snapshot,legal

def ordering():
    dest=HERE/'terminal-order.json'
    if dest.exists():return read(dest)
    groups=defaultdict(list)
    for file in sorted((HERE/'supervision').glob('*.json')):
        rec=read(file);training=read(HERE/'train'/file.name);items=[]
        for r in rec['rows']:
            options=set(r['joint'])|{r['wave9']}
            if len(options)<2:continue
            key=hashlib.sha256(f"paired-state-geodesic-v1:{rec['geometry']}:{r['step']}".encode()).hexdigest()
            tier=(int(r['wave9'] in r['true']),int(not r['before']),int(r['slack']>2),key)
            items.append((tier,[rec['name'],r['step'],sorted(options),key]))
        if not items:continue
        items.sort();primary=items[0][1];groups[(0,training['outcome']=='SUCCESS',items[0][0][0])].append(primary)
        alternatives=[a for a in items[1:] if abs(a[1][1]-primary[1])>=3]
        if alternatives:groups[(1,training['outcome']=='SUCCESS',alternatives[0][0][0])].append(alternatives[0][1])
    order=[]
    for turn in (0,1):
        blocks=[sorted(groups[(turn,success,correct)],key=lambda x:x[-1],reverse=True) for success in (False,True) for correct in (0,1)]
        while any(blocks):
            for b in blocks:
                if b:order.append(b.pop())
    write(dest,order);return order

def case(name,t,options):
    rec=read(HERE/'train'/(name+'.json'));row=rec['row'];state=next(z for z in rec['states'] if z['step']==t)
    baseline=rec['actions'];result={};published={};prefix=baseline[:t];suffix=baseline[t:];e=env(row)
    @lru_cache(8192)
    def reference(v,pair):return int(q9(v,pair).argmax())
    def begin():
        e.reset();pair=(None,None)
        for digit in prefix:pair=step(e,int(digit))
        assert snapshot(e.view)[3:]==state['view'][3:] and list(pair)==state['previous']
        return pair
    pair=begin();assert int(reference(e.view,pair))==state['wave9']
    for i,digit in enumerate(suffix):
        published[(e.view,pair,e.steps%2)]=i;pair=step(e,int(digit))
    assert e.status.name==rec['outcome']
    for a in options:
        pair=begin();actions=[str(a)];pair=step(e,a);services=[];fresh=0;reused=0
        while e.status is Status.RUNNING:
            key=(e.view,pair,e.steps%2);at=published.get(key)
            if at is not None:
                remain=len(suffix)-at;end=e.steps+remain
                if end<=e.limit and (rec['outcome']!='LIMIT' or end==e.limit):
                    for digit in suffix[at:]:actions.append(digit);pair=step(e,int(digit))
                    reused=remain;break
            d=reference(e.view,pair);actions.append(str(d));pair=step(e,d);fresh+=1
        assert e.status is not Status.RUNNING
        result[str(a)]=dict(actions=''.join(actions),outcome=e.status.name,total_steps=e.steps,end=[e.position,e.fuel,e.health],
                           evaluated=fresh,physically_replayed=reused)
    own=str(state['wave9']);assert result[own]['actions']==suffix and result[own]['outcome']==rec['outcome']
    return dict(name=name,geometry=row['geometry'],step=t,previous=state['previous'],own=int(own),actual_down=state['truth'],trips=result)

def main():
    p=ArgumentParser();p.add_argument('--cap',type=int,default=180);arg=p.parse_args()
    for i,(name,t,options,_) in enumerate(ordering()[:arg.cap]):
        dest=HERE/'terminal'/(f'{i:04d}-'+name+'.json')
        if not dest.exists():write(dest,case(name,t,options))
        if (i+1)%10==0:print('paired terminal states',i+1,flush=True)
if __name__=='__main__':main()
