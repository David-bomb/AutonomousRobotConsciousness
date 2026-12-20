"""Trace student batches independently from task labels, source banks and PCG64.
No fitting, rollout or adaptive data selection. Check both arms and all update boundaries.
"""
from scope112 import *
from collections import Counter,defaultdict
import math,zlib
import numpy as np
import drawproof112 as dp,apprentice112 as st,quartetuse112 as qu
import winnercheck112 as source
HERE=Path(__file__);OUT=X/'checks/student-draws'/digest(HERE)[:10]
def pair(folder,part,signature=None):
    f=folder/'A'/part;h=digest(f)
    require(h==digest(folder/'B'/part)and(signature is None or h==signature),name(f))
    return read(f)
def sampler(k,spec):
    key=spec['native'];teacher=spec['teacher']
    base=st.PAIRS/('second' if k=='S38'else 'first')
    require(qu.verified(base)['result']==teacher,'paired source')
    meta=pair(base,'result.json',teacher)
    paths=meta['order']if k=='S38'else sorted(meta['order'])
    index=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    raw=[];rot=[];pos=[];parents=[]
    for t in paths:
        labels=pair(base,'tasks/'+t+'.json',meta['files'][t])
        group=meta['labels']['new'][t]['family']
        for tag in labels['tags']:
            typ='anchor' if tag['kind']=='anchor'else tag['winner']
            i=len(raw);raw.append([t,typ]);index[typ][group][t].append(i)
            if typ=='anchor':pos.append(-1)
            else:pos.append(len(rot));rot.append([t,typ])
    def options(key):
        fam=index[key];return [[fam[g][i] for i in sorted(fam[g])] for g in sorted(fam)]
    groups=[options(g) for g in ('anchor','old','new')]
    require(len(set(paths))==len(meta['files'])==len(paths)==960 and all(groups),'teacher strata')
    inputs=[key,teacher,k]
    if k=='S38':
        side=next(p for p in (X/'native-direct',X/'side') if (p/'verified.json').is_file() and read(p/'verified.json')['result']==spec['side'])
        v=qu.verified(side);require(v['gate'],'side rejection')
        parents=pair(side,'result.json',spec['side'])['parents'];inputs.append(spec['side'])
        sidegroups=[]
        for indicator in (True,False):
            q=defaultdict(list)
            for i,row in enumerate(parents):
                if row['helpful']==indicator:q[row['family']].append(i)
            sidegroups.append([q[f]for f in sorted(q)])
        require(all(sidegroups),'empty case')
    require(spec['seed']==95002 and spec['batch']==96,'seed')
    engines,draw,shape=dp.streams(st.LEARN/k,'A','W1',dict(inputs=[key],seed=95002))
    rng=engines['pcg'];n=shape['native_n'];off=n+len(raw)
    total=off+(8*len(rot)if k=='S37'else 8*len(parents))
    def choose():
        ix=draw();at=48
        for buckets,count in zip(groups,(24,12,12),strict=True):
            for f in rng.integers(len(buckets),size=count):
                tasks=buckets[f];lst=tasks[rng.integers(len(tasks))]
                ix[at]=n+lst[rng.integers(len(lst))];at+=1
        if k in ('S37','S38'):
            jumped=np.random.Generator(rng.bit_generator.jumped())
            if k=='S37':
                ix[72:]=off+8*np.array([pos[u-n]for u in ix[72:]])+jumped.integers(8,size=24)
            else:
                at=72
                for buckets,count in zip(sidegroups,(16,8),strict=True):
                    for f in jumped.integers(len(buckets),size=count):
                        tmp=buckets[f]
                        ix[at]=off+8*tmp[jumped.integers(len(tmp))]+jumped.integers(8)
                        at+=1
        return ix
    return rng,choose,dict(inputs=inputs,width=n,offset=off,rows=total,mapping=raw),rot,parents
def check(k):
    require(k in ('S37','S38','H29','prior','chosen'),'not a registered student')
    root=st.LEARN/k;v=qu.verified(root);spec=read(root/'registration.json')['spec']
    require(spec['key']==v['key']==k and spec['sites'][-1]==st.USES[k] and spec['transfer']=='weights-only; new Adam','program')
    rng,draw,bank,rot,parents=sampler(k,spec)
    actual=pair(root,'bank.json');require(all(actual[key]==val for key,val in bank.items()),'address map')
    sig,order,addresses,extra=qu.added('native')
    require(sig==spec['native'] and len(addresses)==bank['width'],'native')
    materials=source.FULL;f=materials/'A/selected.z'
    require(digest(f)==digest(materials/'B/selected.z'),'native bytes')
    selected=json.loads(zlib.decompress(f.read_bytes()))['native']
    receipt=read(source.OUT/'verified.json')
    require(sha(pack(selected))==receipt['evidence']['final'] and set(selected)=={r[0]for r in order},'source')
    for arm in 'AB':
        m=st.source_receipt(st.selected_parent(k),arm)[0]
        require(st.receipt(m)==spec['ancestor'],'wrong ancestor')
    prev=spec['ancestor']['key'];beg=0;initial=None;total=0.;changed=0
    history={};tasks=Counter();aug=Counter();teachers=Counter();side=Counter();direction=Counter();sign=Counter()
    for end in spec['sites']:
        title=k+'-'+str(end);batch=v['outcomes'][title];duo={}
        for arm in 'AB':
            m,s,buf,info=dp.fetch(root,arm,title,'updates',end);t=m['identity']
            require(info==batch['stats']and m['semantic']==batch['key'],'outcome')
            duo[arm]=(m['semantic'],dp.fingerprint(s),sha(buf),t)
        require(duo['A']==duo['B'],'paired state and tape')
        require(t['inputs']==bank['inputs'] and t['parent']==prev and t['start_step']==beg and t['seed']==95002,'lineage')
        require(benefit(info,beg,spec,initial,t),'reset or incomplete handoff')
        lines=[json.loads(r)for r in buf.splitlines()]
        indices=np.stack([draw()for _ in range(beg,end)]).astype('<i8')
        require(np.array_equal(indices,np.asarray([r['indices']for r in lines]))and sha(indices.tobytes())==info['draw_hash'],'PCG mismatch')
        require(indices.min()>=0 and indices.max()<bank['rows'],'bounds')
        gradients=0
        for i,r in enumerate(lines,beg+1):
            require(i==r['step']and math.isfinite(r['loss'])and math.isfinite(r['norm'])and r['norm']>=0,'invalid loss')
            total+=r['loss'];gradients+=r['norm']>0
        changed+=gradients
        require(sha(np.asarray([r['loss']for r in lines],dtype='<f8').tobytes())==info['loss_hash'] and
            info['loss']==total/end and info['draws']==96*end and info['nonzero']==gradients,'learning statistics')
        require(s['queue']==dict(i=end,pcg=rng.bit_generator.state) and s['counters']==dict(updates=end,draws=96*end)and
            s['history']==dict(total=total,nonzero=changed),'cursor and history')
        require(len(s['adam']['state'])==10 and all(float(a['step'])==end for a in s['adam']['state'].values()),'Adam')
        codes=addresses[indices[:,:48].ravel()]
        tasks.update(order[c//8][0]for c in codes)
        n=bank['width'];off=bank['offset']
        teachers.update(bank['mapping'][a-n][1] for a in indices[:,48:72].ravel())
        if k=='S38':
            for a in indices[:,72:].ravel():
                p=parents[(a-off)//8];side[p['task']]+=1;direction[int((a-off)%8)]+=1;sign[str(p['helpful'])]+=1
            require(sign['True']==16*end and sign['False']==8*end,'side strata')
        elif k=='S37':
            for a in indices[:,72:].ravel():
                p=rot[(a-off)//8];teachers[p[1]]+=1;direction[int((a-off)%8)]+=1;aug[p[0]]+=1
        else:teachers.update(bank['mapping'][a-n][1]for a in indices[:,72:].ravel())
        require(side==batch['exposures'] and teachers['anchor']==24*end and sum(tasks.values())==48*end,'exposure')
        if k!='S38':require(teachers['old']==teachers['new']==12*end,'old/new')
        prev=m['semantic'];initial=dp.fingerprint(s)
        history[title]=dict(cursor=dp.fingerprint(s['queue']),initial=t['initial'],parent=t['parent'],semantic=prev,updates=end-beg,nonzero=gradients,draw_hash=info['draw_hash'])
        beg=end
    roles=Counter()
    for tid,v0 in tasks.items():
        if tid in extra:roles['extra']+=v0
        if selected[tid]['source_branch']in source.PPO:roles['PPO-derived']+=v0
    case=save(OUT/(k+'-addresses.json'),dict(native=tasks,side=side,oriented=aug))
    summary=dict(check=digest(HERE),registration=v['registration'],label=k,scope='source, PCG, cursor, state, counts, loss values. No replay of backward.',
        ancestor=spec['ancestor'],bank=digest(root/'A/bank.json'),keys=bank['inputs'],history=history,updates=beg,draws=96*beg,nonzero=changed,
        native=sum(tasks.values()),sources=roles,teachers=teachers,extra_orientations=direction,side_classes=sign,side_maps=len(side),
        side_draws=sum(side.values()),evidence=case)
    save(OUT/(k+'.json'),summary)
    print(name(OUT),k,beg,changed,dict(roles),dict(teachers),len(side),sum(side.values()),flush=True)
def benefit(info,beg,spec,initial,t):
    return t['initial']==initial if beg else info['probe']['before']==spec['ancestor']['weights']
if __name__=='__main__':
    st.torch.set_num_threads(1)
    for label in sys.argv[1:]:check(label)
