"""Apply the independent input audit to the two actual banks consumed by W1 and A11."""
from scope112 import *
import cornerproof112 as check,walkproof112 as physical
from collections import Counter
import numpy as np,zlib
HERE=Path(__file__);OUT=X/'checks/main-features'/digest(HERE)[:10]
BASE=X/'experience'
def confirm(k,source,tasks,labels,plan):
    mode='native'if k=='W1'else'goal'
    dir_=X/'cross'/k
    t=read(dir_/'registration.json')
    require(read(dir_/'verified.json')['registration']==digest(dir_/'registration.json') and
        t['spec']['banks'][mode]['file']==plan['file'],'correct input')
    group='task' if mode=='goal'else'parent'
    spec=read(check.twin(BASE,mode+'/bank.json',plan['file']))
    counters=Counter();seen=[];sha_list=[]
    for i,record in enumerate(spec['shards']):
        path=check.twin(BASE,mode+f'/{i:03}.npz',record['file'])
        sha_list.append(digest(path));offset=0
        with np.load(path,allow_pickle=False)as z:bank={k:z[k] for k in z.files}
        if mode=='native':
            cells=bank.pop('grids')
            require(cells.dtype==np.uint8 and cells.max()<=7,'native grid codes')
            bank['packed_grid']=cells[:,:,::2]+16*cells[:,:,1::2]
        require(set(bank)=={'geometry','local','action','reward','packed_grid','orientation',group},'model inputs')
        for tid in record['tasks']:
            r=tasks[tid];case=labels[tid];parent=case['parent']if group=='task'else tid
            require(spec['ordered'][len(seen)]==[tid,parent,r['family']],'task order')
            env=physical.Arena(r);d=env.distance();h=env.least(d)
            seq=case['commands'];steps=len(seq);end=offset+8*steps
            require(np.all(bank[group][offset:end]==len(seen)) and
                    np.array_equal(bank['orientation'][offset:end],np.repeat(np.arange(8),steps)),'assignment')
            require(h==r['feasible_length'] and abs(case['actual_return']-(1-physical.grade(steps,h)))<=1e-14,'reward')
            if group=='parent':physical.audit(env,case,(d,h))
            else:
                pos=env.a;fuel=env.fuel;health=env.health
                for j,c in enumerate(seq,1):
                    after=env.moves(pos)[int(c)];fuel-=1;health-=1-j%2
                    if pos!=after:
                        if env.map[after]=='F':fuel=100
                        if env.map[after]=='R':health=100
                    pos=after
                    require((pos==env.b and j==steps)or(j<steps and pos!=env.b and j<env.limit and fuel>0 and health>0),'terminal')
            obs,_,_=check.arrays(env,case,[check.wave(env,s)for s in 'FR'])
            offset=check.oriented(bank,obs,offset,dict(case,name=r['name']),0,'checked',[],[])
            require(offset==end,'size')
            counters.update(rows=8*steps,maps=1,unknown=int(np.count_nonzero(obs[6]==1)),baseline=steps,detours=h>d,
                        goal_relabelled=group=='task',padding=8*steps*(4096-env.n))
            seen.append(tid)
        require(offset==record['states']==len(bank['action']),'complete shard')
    require(seen==sorted(labels) and counters['rows']==plan['states']==spec['states'],'total')
    return dict(sources=sha_list,registered=digest(dir_/'registration.json'),input=plan['file'],totals=counters)
def main():
    d=read(BASE/'verified.json');spec=d['detail']
    require(digest(BASE/'registration.json')==d['registration'],'registration')
    sel=check.twin(BASE,'selected.z',spec['data'])
    saved=json.loads(zlib.decompress(sel.read_bytes()))
    table={r['task_id']:r for r in physical.curriculum()['family']['native']}
    target={r['task_id']:r for rows in saved['goals']['bank'].values() for r in rows}
    native=confirm('W1',saved,table,saved['native'],spec['native'])
    print('W1',native['totals'],flush=True)
    goals=confirm('A11',saved,target,saved['goals']['best'],spec['goal'])
    print('A11',goals['totals'],flush=True)
    save(OUT/'verified.json',dict(sources=[digest(p)for p in [HERE,check.HERE,Path(physical.__file__),X/'lengths112.py',D/'maze/levels.py']],
         input=digest(sel),samples=dict(W1=native,A11=goals),
         scope='Every cell and scalar, all eight variants, two independent generation receipts. Counts for unknown cells before orientation expansion.'))
    print(name(OUT),flush=True)
if __name__=='__main__':main()
