"""Independent offline sampler, state handoff and accounting audit. CPU only.
All numerical training receipts are reopened for both arms. Never evaluates a policy.
"""
from bridge112 import *
import providers112 as train,thin112 as thin
import math,collections,hashlib
LOC=X/'checks/draw-sequences'/digest(Path(__file__))[:10]
def aux(values,person):
    h=hashlib.blake2b(np.asarray(values,dtype='<i8').tobytes(),person=person,digest_size=16)
    return np.random.default_rng(int.from_bytes(h.digest(),'little'))
def sources(label):
    require(label in (*train.PREP,*thin.TX),'unknown '+label)
    return train.OFFSHOOT/label if label in train.PREP else thin.TX[label]
def bank(base,kind):
    f=base/kind/'bank.json';spec=read(f);ix=[];fam=collections.defaultdict(list)
    for i,(_,par,group)in enumerate(spec['ordered']):fam[group].append((par,i))
    for j,ch in enumerate(spec['shards']):
        p=f.parent/f'{j:03}.npz'
        require(digest(p)==ch['file'],'changed shard')
        with np.load(p,allow_pickle=False)as z:
            code=z['parent' if kind=='native' else 'task'].astype('int64')*8+z['orientation']
            require(code.size==ch['states'],'shard length');ix.append(code)
    code=np.concatenate(ix)
    count=np.bincount(code,minlength=len(spec['ordered'])*8)
    require(len(count)==len(spec['ordered'])*8 and len(code)==spec['states'] and
            np.all(count>0) and np.all(code[:-1]<=code[1:]),'rows and order')
    return digest(f),fam,np.r_[0,np.cumsum(count)],spec['ordered']
def streams(root,arm,key,t):
    g=np.random.default_rng(t['seed'])
    fields=dict(pcg=g)
    if key in train.MCP:
        h=np.random.default_rng(95003);fields['rng2']=h
        spec,d=train.bundle(train.MC,arm)
        require(t['inputs']==[key,d['raw']],'MC receipt')
        flags=[]
        for i,s in enumerate(spec['shards']):
            p=train.MC/arm/'part'/f'{i:02}.npz';require(digest(p)==s['data'],'MC shard')
            with np.load(p,allow_pickle=False)as z:flags.extend(z['augmented'].tolist())
        pools=[np.where(np.asarray(flags)==i)[0]for i in [0,1]]
        require(sum(map(len,pools))==len(flags),'non-binary')
        def draw():
            first=pools[0][g.integers(len(pools[0]),size=48)]
            last=pools[1][h.integers(len(pools[1]),size=48)]
            return np.r_[first,last]
        return fields,draw,dict(populations=list(map(len,pools)),roles=['base','goal'])
    if key in train.ROLLOUT:
        spec,_=train.bundle(train.VALUES,arm);p=train.VALUES/arm/'train.npz'
        require(t['inputs']==[key,digest(p)]and spec['data']==t['inputs'][1],'policy values')
        with np.load(p,allow_pickle=False)as z:
            dist=z['old'];rew=z['returns'];n=len(z['parent'])
            options=np.array([i for i in range(n)if rew[i][np.argmax(dist[i])]==0 and max(rew[i])>0])
        def pick():
            return np.r_[options[g.integers(len(options),size=32)],g.integers(n,size=32)]
        return fields,pick,dict(populations=[len(options),n],roles=['correctable','any'])
    base=key[1] if key in thin.TX else '1'
    add=key[2]if key in thin.TX and key[0]=='A'else '1'if key.startswith('goal-count-')else None
    h={'0':train.OLD,'P':thin.nc.NATIVE_CUT/arm,'1':train.PACKED/arm}
    sig,fams,edge,items=bank(h[base],'native')
    require(sig==t['inputs'][0],'native receipt')
    sizes=dict(native=len(items),native_n=int(edge[-1]),extra=None)
    ext=key in train.ADDED or key.startswith('goal-count-')
    if ext:
        kind='size' if not add else 'goals'
        home=train.stage_location(kind,False)
        extra,doc=train.bundle(home,arm)
        require(doc['detail']['gate']and t['inputs'][1]==sha(pack(extra)),'augmentation')
        for i,v in enumerate(extra['shards']):
            require(digest(home/arm/'part'/f'{i:04}.npz')==v['file'],'extra file')
        if not add:
            cap=72 if key==train.ADDED[0]else len(extra['ids'])
            require(len(extra['lengths'])>=cap,'size')
            for i,f in enumerate(extra['families'][:cap]):fams[f].append((None,len(items)+i))
            edge=np.r_[edge,edge[-1]+np.cumsum(np.repeat(extra['lengths'][:cap],8))]
            sizes['extra']=cap
    if add:
        h['P']=thin.BASE_NOM/arm
        sig,groups,gedge,names=bank(h[add],'goal')
        require(sig==t['inputs'][-1],'goal receipt')
        sizes.update(goal=len(names),goal_n=int(gedge[-1]))
        goals=[]
        for f in sorted(groups):
            by=collections.defaultdict(list)
            for parent,i in groups[f]:by[parent].append(i)
            goals.append([by[p]for p in sorted(by)])
        if ext:
            ref={v:k for k,v in enumerate(extra['ids'])}
            options=[[ref[i]for i in extra['options'][n[0]]] for n in names]
            more=np.r_[0,np.cumsum(np.repeat(extra['lengths'],8))]
            sizes.update(extra=len(ref))
    choices=[np.array([i for _,i in fams[f]],dtype='int64')for f in sorted(fams)]
    def pick():
        family=g.integers(len(choices),size=96); task=np.zeros(96,dtype=np.int64)
        for k,options0 in enumerate(choices):
            loc=np.flatnonzero(family==k)
            task[loc]=options0[g.integers(len(options0),size=len(loc))]
        orient=task*8+g.integers(8,size=96)
        z=g.integers(edge[orient],edge[orient+1])
        if not add:return z
        r=aux(z,b'E103-goals');q=[]
        for f in r.integers(len(goals),size=48):
            parents=goals[f];pp=parents[r.integers(len(parents))]
            q.append(pp[r.integers(len(pp))])
        codes=np.array(q)*8+r.integers(8,size=48)
        sel=r.integers(gedge[codes],gedge[codes+1])
        z[48:]=edge[-1]+sel
        if not ext:return z
        u,v=aux(z,b'E103-goal-count').random((2,48))
        for i,ct in enumerate(codes):
            valid=options[q[i]]
            if u[i]>=.5 or not valid:continue
            local=valid[0 if key=='goal-count-one-extra' else int(v[i]*len(valid))]
            row=local*8+ct%8
            # Map the midpoint of the old slot onto the replacement interval.
            rpos=(sel[i]-gedge[ct]+.5)/(gedge[ct+1]-gedge[ct])
            z[48+i]=edge[-1]+gedge[-1]+more[row]+int(rpos*(more[row+1]-more[row]))
        return z
    return fields,pick,sizes
def proof(key):
    root=sources(key);spec=read(root/'registration.json')['spec'];done=read(root/'verified.json')
    require(done['registration']==digest(root/'registration.json')and done['label']==key,'final')
    report={};tx=spec.get('start',spec.get('transfer'))
    needs=key.startswith('A')or tx=='W8192 complete'
    tasks=spec['sites'];first=key+'-'+str(tasks[0]);mother=None
    if needs:mother='W'+key[1] if key.startswith('A')else 'W1'
    prev=None;pre=None
    for end in tasks:
        tag=key+'-'+str(end);r={}
        for arm in 'AB':
            m,s,tape,info=fetch(root,arm,tag,'updates',end)
            require(info==done['records'][tag]['stats'] and m['semantic']==done['records'][tag]['key'],'summary '+tag)
            r[arm]=(m['semantic'],fingerprint(s),sha(tape),m['identity'],info)
        require(r['A']==r['B'],'pair '+tag)
        t=m['identity']
        if tag==first:
            require(t['seed']==95002 and t['start_step']==(8192 if needs else 0),'first')
            generator,draw,dims=streams(root,'A',key,t)
            # Same physical inputs on B, corroborated by hash, array layout and coverage.
            gb,_,db=streams(root,'B',key,t)
            require(dims==db,'dimensions');net_sum=0.;signals=0;seen=0
            if mother:
                for side in 'AB':
                    pm,ps,*_=fetch(sources(mother),side,mother+'-8192','updates',8192)
                    require(t['parent']==pm['semantic']and t['initial']==fingerprint(ps),'incomplete W handoff')
                    require(ps['counters']['updates']==8192 and ps['queue']['i']==8192,'W cursor')
                net_sum=ps['history']['total'];signals=ps['history']['nonzero'];seen=ps['counters']['draws']
                generator['pcg'].bit_generator.state=ps['queue']['pcg']
            elif spec.get('parent'):require(spec['parent']==t['parent'],'wrong initial parent')
            elif spec.get('initial'):require(spec['initial']['key']==t['parent'],'wrong provider initial')
        else:
            require(t['start_step']==pre and t['parent']==prev and t['initial']==initial and t['inputs']==inputs,'continuity')
        vals=[];draws=[];nz=0
        for i,row in enumerate(tape.splitlines(),1+t['start_step']):
            item=json.loads(row);v=draw()
            require(i==item['step'] and item['indices']==v.tolist(),f'{tag} different draw {i}')
            require(math.isfinite(item['norm'])and item['norm']>=0 and math.isfinite(item['loss']),'nonfinite')
            nz+=item['norm']>0;net_sum+=item['loss'];seen+=len(v)
            vals.append(item['loss']);draws.append(v)
        require(i==end and info['draw_hash']==sha(np.asarray(draws,dtype='<i8').tobytes())
                and info['loss_hash']==sha(np.asarray(vals,dtype='<f8').tobytes()),'batch log')
        signals+=nz
        require(info['nonzero']==nz and info['loss']==net_sum/end and info['draws']==seen and
                s['history']==dict(total=net_sum,nonzero=signals)and s['counters']==dict(updates=end,draws=seen),'stats')
        require(s['queue']==dict(i=end,**{k:v.bit_generator.state for k,v in generator.items()}),'PCG continuation')
        require(len(s['adam']['state'])==10 and all(float(v['step'])==end for v in s['adam']['state'].values()),'Adam counter')
        inputs=t['inputs'];prev=m['semantic'];pre=end;initial=fingerprint(s)
        report[tag]=dict(key=prev,begin=t['start_step'],end=end,draws=len(vals)*spec['batch'],nonzero=nz,manifest=info['draw_hash'],pcg=fingerprint(s['queue']),validated_initial=t['initial'])
    require(prev==done['last'],'end')
    save(LOC/(key+'.json'),dict(check=digest(Path(__file__)),registration=done['registration'],state_origin=mother,
            batches=report,sizes=dims,inputs=inputs,scope='regenerate indices, both receipts, cursor, every draw, loss history and handoff; no independent gradient recomputation'))
    print(name(LOC),key,len(report),sum(x['draws']for x in report.values()),mother,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    for key in sys.argv[1:]:proof(key)
