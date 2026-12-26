"""M-40. Post-freeze training-only measurement of A47 deviations on R46 wins.
The actions and the whole remaining greedy policy on each arm are fixed. No updates, no assessment.
"""
from scope112 import *
import cutlist112
import freshcopy112 as disk
import forkpanel112 as forks
import effectbound112 as interval
import policyvalue112 as audit
import zlib,subprocess
from collections import Counter
import numpy as np
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/complete-wins'/digest(ENTRY)[:10]
S=audit.shape
TARGETS={'hist':'hist','live':'A'}
SEAL=X/'late/M1/durable.json'
BOOK=disk.CHAIN/'M1.json'
CLOSED=disk.BASE/'M1.json'
ORDER=('hist','live')
def folded(policy):
    require(policy in TARGETS,'diagnostic arm')
    return BASE/policy
def oldfile(path):
    return json.loads(zlib.decompress(path.read_bytes()))

def sources(policy):
    """No dev files or simulated steps. Reopen the already authenticated training panel."""
    arm=TARGETS[policy]
    x=X/'dependencies.json';p=read(BOOK);seal=read(CLOSED)
    require(p['through']==seal['level']=='M1'and seal['graph']==digest(BOOK)and
            seal['files'][name(SEAL)]['sha256']==digest(SEAL),'M1 not archived')
    hyp=interval.OUT/policy/'A47'
    values=audit.OUT/policy/'A47'
    results=read(values/'verified.json');bound=read(hyp/'verified.json')
    require(bound['measure']==digest(values/'verified.json') and bound['arms'][arm]==digest(hyp/(arm+'.json')) and
           results['records'][arm]==digest(values/(arm+'.json')),'prediction coverage')
    if arm=='hist':
        weights=S.checked_index()['R46'];m=read(A/'manifest.json')
        require(digest(A/'manifest.json')==read(A/'seal.json')['manifest']and
            m['files'][name(weights)]['sha256']==read(x)['main']['R46']['weight']==digest(weights),'original copy')
        rows=read(S.CASES)['native'];parent=S.history_parent('R46')
    else:
        d=read(BOOK)['actors']['R46']
        for who in 'AB':
            path=(D/d['signatures'][who]['marker']).parent/'state.pt';key=seal['files'][name(path)]['sha256']
            require(digest(disk.DATA/key)==digest(path)==key==d['signatures'][who]['state_bytes'],'copy')
        rows=S.bundle(S.LAYOUT,arm)[0]['family']['native']
        parent=S.source_receipt(S.pathspec('R46'),arm)
        require(d['key']==parent[0]['semantic'] and d['weights']==parent[0]['weights'] and
                bound['arms']['A']==bound['arms']['B'] and results['records']['A']==results['records']['B'],'own parent')
    z,tapes,info=S.canonical('A47',arm);z2,v,labels=S.train_arrays('A47',arm)
    require(info['parent']==S.initial_weights(parent[1]['net'])==results['initial'] and
            S.act.summary_tensor(z)==S.act.summary_tensor(z2),'teacher')
    require(info['inputs']==sha(pack(rows)) and len(rows)==len(tapes)==len(set(t['name']for t in tapes))==960 and
        all('train'in t['name'] and t['name']==r['name'] for t,r in zip(tapes,rows,strict=True)),'train scope')
    root=forks.fork_root('A47',arm=='hist')
    corpus=oldfile(root/'data.z')if arm=='hist'else S.bundle(root,arm)[0]
    starts=np.flatnonzero(z['step'].numpy()==0)
    size=np.diff(np.r_[starts,len(z['action'])])
    require(len(starts)==960 and starts[0]==0 and (size>0).all() and
            corpus['targets']==labels['target_file'] and corpus['panel']==info,'grouping')
    mask=np.ones_like(v['mask'],dtype=bool)
    mask[np.arange(len(z['action'])),z['action'].numpy()]=False
    missing=(mask&~v['mask'])
    wins=[i for i,t in enumerate(tapes)if t['success']]
    checks=[i for i in range(960) if not tapes[i]['success']][:2]
    selected=sorted(wins+checks)
    require(len(wins)==results['cases']['greedy_wins'] and len(checks)==2 and len(set(selected))==len(selected)
            and np.array_equal(missing,mask&z['won'].numpy()[:,None]) and
            int(missing.sum())==results['cases']['masked']==int(size[wins].sum())*7,'mask')
    require(all(int(size[i])==tapes[i]['steps'] for i in wins),'repeated observation on winning path')
    for i in range(960):
        require(bool(z['won'][starts[i]])==tapes[i]['success']and
                ''.join(map(str,z['action'][starts[i]:starts[i]+size[i]].tolist()))==tapes[i]['commands'][:size[i]],'sequence')
    h=read(hyp/(arm+'.json'))['maps']
    require(set(h)=={t['name'] for t in tapes},'training ids')
    spec=dict(key=policy,steps='All seven alternatives in input order after each unique prefix. Continue frozen R46. No learning.',
         cases=sha(pack(rows)),seed=95002,selection=selected,winning=wins,controls=checks,actor=info['parent'],prefix=info['tape'],
         unseen=int(missing.sum()),control_count=int(7*size[checks].sum()),full_count=int(7*size.sum()),
         policy=results['training'],workers=2,partitions=[selected[::2],selected[1::2]])
    return dict(spec=spec,mask=mask,rows=rows,tapes=tapes,table=v,old=root/arm/'rides',hashes=corpus['blocks'],z=z,base=starts,size=size,
        changes=h,net=parent[1]['net'],labels=labels,known=bound)

def assets(policy):
    root=interval.OUT/policy/'A47';facts=audit.OUT/policy/'A47'
    return list(dict.fromkeys([ENTRY,Path(cutlist112.__file__),Path(disk.__file__),X/'dependencies.json',SEAL,BOOK,CLOSED,
        A/'seal.json',X/'archive-supplement/seal.json',*S.SHAPECODE,*forks.FOR_FILES,audit.ENTRY,audit.mathcheck.HERE,
        interval.ENTRY,root/'verified.json',facts/'verified.json',S.CASES,forks.fork_root('A47',policy=='hist')/'verified.json']))
def checked(policy):
    root=folded(policy);r=read(root/'registration.json');S.cpu_only()
    require(not (root/'STOP').exists()and {name(x):digest(x)for x in assets(policy)}==r['source'],'changed script or input')
    data=sources(policy)
    require(r['spec']==data['spec'],'program')
    return data,digest(root/'registration.json')

def oldrow(u,i):
    v=u['old']/(str(i)+'.json');path=v.with_suffix('.z')
    require(digest(v)==u['hashes'][str(i)]and digest(path)==read(v)['hash'],'old outcome')
    return oldfile(path)
def file_for(root,i):
    return root/'rows'/f'{i:04d}.json'
def verify(record,key,i,mask,trip):
    require(record['registration']==key and record['index']==i and
        record['task']==trip['name'] and sha(pack(record['payload']))==record['digest'],'row')
    events,stats=record['payload']
    require([v[:2]for v in events]==np.argwhere(mask).tolist(),'all seven')
    for j,a,rec in events:
        require(rec['name']==trip['name'] and rec['commands'].startswith(trip['commands'][:j]+str(a))and
             len(rec['commands'])==rec['steps'] and (.85<=rec['actual_return']<=1. if rec['success']else rec['actual_return']==0.),'saved path')
    return events,stats
def run_worker(policy,part):
    root=folded(policy);u,key=checked(policy);ids=u['spec']['partitions'][part]
    ns=forks.mx.margin_api();net=S.act.cpu_policy(u['net']);hashes={}
    for pos,i in enumerate(ids):
        b=u['base'][i];mask=u['mask'][b:b+u['size'][i]]
        path=file_for(root,i);t=u['tapes'][i]
        if not path.exists():
            events,stats=forks.collect_one(ns,net,u['rows'][i],t,mask,'A47')
            v=[events,stats]
            if i in u['spec']['controls']:require(v==oldrow(u,i),'known failed task')
            data=dict(registration=key,index=i,task=t['name'],digest=sha(pack(v)),payload=v)
            verify(data,key,i,mask,t)
            save(path,data)
        verify(read(path),key,i,mask,t)
        hashes[str(i)]=digest(path)
        if not pos%5 or pos==len(ids)-1:print(utc(),policy,part,pos+1,len(ids),i,flush=True)
    save(root/f'part-{part}.json',dict(registration=key,rows=hashes))

def register():
    S.cpu_only()
    require(SEAL.is_file()and CLOSED.is_file(),'post-freeze archive required')
    for policy in ORDER:
        spec=sources(policy)['spec'];root=folded(policy)
        print(name(root),S.pin(root,spec,assets(policy)),len(spec['winning']),spec['unseen'],spec['controls'],flush=True)
def run():
    jobs=[]
    for policy in ORDER:
        root=folded(policy)
        reg=read(root/'registration.json')
        require(reg['spec']['key']==policy and not (root/'STOP').exists(),'registration')
        for part in range(2):
            if (root/f'part-{part}.json').exists():continue
            log=root/(f'{part}-'+utc().replace(':','-')[:19]+'.log')
            with log.open('xb') as f:
                p=subprocess.Popen([sys.executable,'-B','-u','-X','utf8',str(ENTRY),'part',policy,str(part)],stdout=f,stderr=subprocess.STDOUT)
                jobs.append((policy,part,p))
    print(utc(),[(k,n,p.pid)for k,n,p in jobs],flush=True)
    codes=[(k,n,p.wait())for k,n,p in jobs]
    require(not any(c for _,_,c in codes),str(codes))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='register':register()
    elif mode=='part':run_worker(sys.argv[2],int(sys.argv[3]))
    elif mode=='run':run()
    else:raise ValueError('mode')
