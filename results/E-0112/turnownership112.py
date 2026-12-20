"""H-16. Matched initial moves, native orientation only. A successful R44 fork is not a measured R45 continuation."""
from scope112 import *
import cutlist112
import turnfit112 as turns
import numpy as np,zlib
from collections import Counter
ENTRY=Path(__file__);BASE=X/'checks/start-owner'/digest(ENTRY)[:10]
def load(arm):
    hist=arm=='hist'
    root=turns.t_control()if hist else turns.T_BANK
    parent=root/'verified.json';cert=read(parent)
    require(cert['registration']==digest(root/'registration.json'),'origin')
    if hist:
        require(digest(root/'data.z')==cert['data'],'archive control')
        content=json.loads(zlib.decompress((root/'data.z').read_bytes()))
    else:content=turns.bundle(root,arm)[0]
    table=content['tapes'];z,s=turns.start_train(arm)
    require(sha(pack(table))==s['tapes'],'data')
    bank=turns.profile_base('T46',hist)
    x,tapes,stats=turns.view_data('T46',arm)
    require(stats['parent']==s['actors'][1] and sha(pack(read(turns.CASES)['native']))==stats['inputs'],'R45')
    first=x['step'].eq(0)
    require(int(first.sum())==len(tapes)==len(table)==960,'complete')
    actual=x['action'][first].tolist();q=z['q'][::8].argmax(1).tolist();expect=z['r'][::8]
    require(tuple(expect.shape)==(960,8),'row dimensions')
    totals=Counter();evidence={}
    for i,(r,b)in enumerate(zip(read(turns.CASES)['native'],tapes,strict=True)):
        k=r['task_id'];v=table[k];a=int(b['commands'][0])
        require(r['name']==b['name'] and 'train'in b['name'] and a==actual[i],'R45 native action')
        old=v['rides'][a];g=v['greedy']
        require(old['name']==b['name']and old['commands'][0]==str(a)and len(v['rides'])==8,'R44 fixed first move')
        values=[p['actual_return'] for p in v['rides']]
        require(np.array_equal(np.asarray(values,dtype='f4'),expect[i].numpy()),'orientation')
        first_change=next((j+1 for j,(u,w)in enumerate(zip(old['commands'],b['commands']))if u!=w),None)
        require(first_change is not None or old['commands']==b['commands'],'prefix')
        if not first_change:require(all(old[t]==b[t]for t in ('actual_return','status','success','services','steps','bumps')),'inconsistent outcome')
        both=old['success'] and b['success']
        r44_only=old['success']and not b['success'];r45_only=b['success']and not old['success']
        totals.update(maps=1,own_r44=v['rides'][g]['success'],own_r45=b['success'],r44_with_r45_start=old['success'],
            different_policy_start=(a!=g),different_logit_argmax=q[i]!=a,different_continuation=first_change is not None,
            changed_rewards=old['actual_return']!=b['actual_return'],both=both,only_r44=r44_only,only_r45=r45_only,
            possible_r44=int(max(values)>0),gains_among_r44_failures=bool(max(values)>0 and not v['rides'][g]['success']))
        evidence[k]=dict(name=r['name'],start=[g,a],r45_batched=q[i],first_difference=first_change,returns=[old['actual_return'],b['actual_return']],
            steps=[old['steps'],b['steps']],outcomes=[old['status'],b['status']],sha=[sha(pack(old)),sha(pack(b))])
    require(totals['own_r44']==s['first']['won'] and totals['own_r45']==stats['wins'] and totals['possible_r44']==s['first']['any_win'],'summary')
    return dict(start=digest(parent),turn=digest(bank/'verified.json'),actors=s['actors'],stats=totals,by_task=evidence)
def main(mode):
    turns.cpu_only()
    require(mode in ('control','live'),'mode')
    p=load('hist'if mode=='control'else'A')
    if mode=='live':require(p==load('B'),'sides')
    d=BASE/mode
    details=save(d/'maps.json',p.pop('by_task'))
    print(name(d),save(d/'verified.json',dict(**p,detail=details,code=digest(ENTRY),mode=mode,
        definition='Only observed R45 first actions compared. R44 and R45 complete the same original start on all training maps. Other R45 starts unobserved.')),dict(p['stats']))
if __name__=='__main__':main(sys.argv[1])
