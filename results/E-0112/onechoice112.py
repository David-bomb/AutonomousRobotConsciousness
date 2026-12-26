"""M-40. Join signed train-only outcomes after one changed action to autonomous A47, without invoking the simulator."""
from scope112 import *
import cutlist112
import fillproof112 as f
from collections import Counter
import math
ENTRY=Path(__file__)
BASE=X/'checks/choice-followup'/digest(ENTRY)[:10]
SOLO=f.BASE/'live'
FREE=X/'checks/training-middle/6e7405aeaf/A47'
def first(a,b):
    if a==b:return None
    return next((j+1 for j,(u,v)in enumerate(zip(a,b))if u!=v),1+min(len(a),len(b)))
def emit():
    require(digest(SOLO/'verified.json')=='64df6d1a9d64dae2ecdad3881619a7c41dd1bb1782dc40ef2e62fb7108355590'and
            digest(FREE/'verified.json')=='95cb4371f50e948e84c1d0ad10d9fb7d0b15ad0a5ffafa80fe7ad1ef2930e9e4','receipt')
    so,aut=read(SOLO/'verified.json'),read(FREE/'verified.json')
    require(so['changed_first']==digest(SOLO/'choices.json') and aut['data']==digest(FREE/'by-map.json')
         and aut['panel']==digest(FREE/'panel.json') and read(FREE/'panel.json')['tape']==digest(FREE/'trips.json'),'links')
    c=f.collect;data,key=c.checked('live');home=c.folded('live')
    choices=read(SOLO/'choices.json');current=read(FREE/'trips.json');meta=read(FREE/'by-map.json')['before']
    binding=read(SOLO/'registration.json')
    require(so['registration']==digest(SOLO/'registration.json') and key==binding['source'][name(home/'registration.json')],'ancestry')
    require(len(meta)==len(current)==len(data['tapes'])==960 and so['first_checks']==len(choices),'counts')
    details={};outcomes=Counter();more=Counter();ways=[[],[],[]]
    for i,(before,after) in enumerate(zip(data['tapes'],current,strict=True)):
        n=before['name'];a=before['commands'];b=after['commands']
        require(n not in details and n==after['name'] and before['geometry']==after['geometry'],'order')
        v=choices.get(n);j=first(a,b)
        require(j==(v['position']if v else None)==meta[n]['first'],'initial deviation '+n)
        if v:
            if before['success']:
                events,_=read(c.file_for(home,i))['payload']
            else:
                events,_=c.oldrow(data,i)
            trial,=[t for k,cmd,t in events if k+1==j and cmd==v['choice'][1]]
            require(v['signature']==sha(pack(trial)) and v['choice']==[int(a[j-1]),int(b[j-1])],'chosen action')
        else:trial=before
        u=trial['commands'];k=first(u,b)
        require(j==first(a,u) and (k is None or j is not None and j<k),'inconsistent fork')
        result=(('retained' if trial['success'] else 'lost') if before['success'] else
                ('gained' if trial['success'] else 'failed'))
        require(not v or result==v['result'],'outcome')
        outcomes[result]+=1
        if k is not None:more[result]+=1
        all3=[before,trial,after]
        for x,t in zip(ways,all3):
            require(t['steps']==len(t['commands']),'length');x.append(t)
        details[n]=dict(first=j,second=k,result=result,actions=[sha(t['commands'].encode()) for t in all3],
            commands=[t['steps']for t in all3],wins=[t['success']for t in all3],
            status=[t['status']for t in all3],services=[t['services']for t in all3],returns=[t['actual_return']for t in all3])
    require(dict(outcomes)==so['first']and len(details)==960,'partition')
    totals={}
    for lab,trips in zip(('R46','one','A47'),ways):
        totals[lab]={k:sum(t[k] for t in trips)for k in ('success','steps','bumps','refuels','repairs')}
        totals[lab]['reward']=math.fsum(t['actual_return'] for t in trips)/len(trips)
    diff={k:[n for n,t in details.items()if t[k][1]!=t[k][2]]for k in ('actions','wins','status','services','returns')}
    result=dict(scope='Greedy policy comparison on 960 training maps. First A47 disagreement then R46 versus autonomous A47; no gradients or simulations.',
            source={name(p):digest(p) for p in (ENTRY,SOLO/'verified.json',FREE/'verified.json',home/'registration.json')},
            maps=save(BASE/'by-map.json',details),first=len(choices),second=sum(more.values()),outcomes=outcomes,
            by_result=more,totals=totals,disagreement=diff)
    h=save(BASE/'verified.json',result)
    print(name(BASE),h,totals,more,{k:len(v)for k,v in diff.items()})
if __name__=='__main__':emit()
