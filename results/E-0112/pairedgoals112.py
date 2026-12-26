"""M-26. Fix order of the second half of a mixed batch separately from its native generator.
Only the diagnostic uses this switch. Both endpoints retain the historical draw convention.
"""
from scope112 import *
import cross112 as train, drawproof112 as proof, slotdelta112 as slot
import safeexec112 as safe,batchgate112 as gate,devproof112 as dev
import collections,hashlib,contextlib
from unittest.mock import patch
np=train.np;torch=train.torch
HERE=Path(__file__);BASE=X/'checks/goal-order'/digest(HERE)[:10];ROOT=BASE/'paired'
LABEL='A11fixed';PARENT='W1-8192';START=8192;CUTS=[12288,16384,24576]
def signed(label,arm):
    root=proof.sources(label);reg=digest(root/'registration.json');check=read(proof.LOC/(label+'.json'))
    require(check['check']==digest(Path(proof.__file__))and reg==check['registration']==read(root/'verified.json')['registration'],'donor')
    parts=[]
    for b in CUTS:
        tag=f'{label}-{b}';m,_,buf,info=proof.fetch(root,arm,tag,'updates',b)
        rows=np.array([json.loads(l)['indices']for l in buf.splitlines()],dtype='<i8')
        require(m['semantic']==check['batches'][tag]['key'] and sha(rows.tobytes())==info['draw_hash']==check['batches'][tag]['manifest'],'indices')
        parts.append(rows)
    cols=np.concatenate(parts);n=check['sizes']['native_n']
    require(cols.shape==(16384,96) and cols[:,:48].max()<n and cols[:,48:].min()>=n and
        cols[:,48:].max()<n+check['sizes']['goal_n'],'ranges')
    return cols[:,:48],cols[:,48:]-n,n,check['inputs']
def same_key(key,arm):return BASE/arm/(key+'.bin')
def prepare(arm):
    original,one,n,inp=signed('A11',arm)
    _,ref,_,other=signed('AP1',arm)
    require(inp[1]==other[1] and inp[0]!=other[0],'route change only')
    sig=save(same_key('goals',arm),ref.astype('<i8').tobytes())
    h=save(same_key('native',arm),original.astype('<i8').tobytes())
    expected=np.concatenate([original,ref+n],axis=1)
    require(np.all(np.any(ref!=one,axis=1)) and int((ref==one).sum())==read(slot.SITE/'AP1--A11.json')['stats']['goal']['identical'],'link')
    return dict(inputs=inp,goals=sig,native=h,expected=sha(expected.astype('<i8').tobytes()),size=n,identical=int((ref==one).sum()))
def orthogonal(generated,relative,n):
    require(generated.shape==(96,) and relative.shape==(48,) and generated[:48].max()<n and relative.min()>=0,'layout')
    return np.concatenate((generated[:48],n+relative))
def fault():
    fn=train.OFF['draw_mixed']
    # Two valid native rows with an identical first half. Change one discarded index, nothing else.
    _,_,a=slot.q.axis(X/'experience','native')
    _,order,idx=slot.q.axis(X/'experience','goal')
    tree=collections.defaultdict(lambda:collections.defaultdict(list))
    for i,(_,t,g) in enumerate(order):tree[g][t].append(i)
    parts=[[items[t] for t in sorted(items)] for _,items in sorted(tree.items())]
    bounds=np.flatnonzero(np.r_[True,idx[1:]!=idx[:-1],True])
    v=np.arange(96,dtype=np.int64);w=v.copy();w[95]+=1
    def original(k):
        with patch.dict(fn.__globals__,base_draw=lambda *_:k.copy()):
            return fn(None,None,None,len(a),parts,bounds)
    t=original(v);u=original(w);q=t[48:]-len(a)
    require(np.array_equal(t[:48],u[:48])and not np.array_equal(t,u)and
            np.array_equal(orthogonal(t,q,len(a)),orthogonal(u,q,len(a))),'discrimination')
    return dict(changed_discarded_index=95,visible_native_differences=int((t[:48]!=u[:48]).sum()),
                goal_differences=int((t!=u).sum()),fixed_goal_differences=0,
                input_sha=[sha(z.tobytes()) for z in (v,w)],tape_sha=[sha(z.tobytes())for z in (t,u)])
def check():
    a,b=map(prepare,'AB');require(a==b,'paired plans')
    checks={}
    for l,r in [('AP0','A10'),('APP','A1P'),('AP1','A11')]:
        f=slot.SITE/(l+'--'+r+'.json');s=read(f)
        require(s['stats']['goal']['additional']==0 and s['stats']['goal']['batches_with_changes']==16384,'historical check')
        checks[l]=dict(proof=digest(f),same=s['stats']['goal']['identical'])
    report=dict(plans=a,proofs=checks,probe=fault(),code=digest(HERE),
        donors={k:digest(proof.LOC/(k+'.json')) for k in ('A11','AP1')})
    save(BASE/'prepared.json',report)
    print(name(BASE),a,report['probe'],flush=True)
def register():
    report=read(BASE/'prepared.json')
    require(report['code']==digest(HERE) and report['plans']==prepare('A')==prepare('B'),'prepared')
    a=read(proof.sources('A11')/'registration.json')
    plan=dict(a['spec']);plan.pop('device');plan.pop('archive')
    require(plan['label']=='A11' and plan['sites']==plan['dev']==CUTS,'control')
    plan.update(label=LABEL,primary=False,order=report['plans'],role='M-26. W1 and its A11 native slots, AP1 goal slots only, fixed by update. No descendants, no selection. Compare endpoints at 24576.')
    files=[D/k for k,h in a['source'].items()]
    require(all(digest(f)==a['source'][name(f)]for f in files),'reference source')
    train.paired_register(ROOT,plan,[*files,HERE,BASE/'prepared.json',*[same_key(k,arm)for arm in 'AB' for k in ('goals','native')],
        Path(slot.__file__),Path(proof.__file__),*[proof.LOC/(k+'.json')for k in ('AP1','A11')]])
def run_arm(arm):
    spec=read(ROOT/'registration.json')['spec']
    training=train.Fitting;pre=train.Batch.pick;old_files=train.data_files
    expected=spec['order'];n=expected['size']
    state={}
    def create(*a,**kw):
        require('actor'not in state,'duplicate actor')
        state['actor']=training(*a,**kw)
        return state['actor']
    def files(arm0,k):
        require(k==LABEL and arm==arm0,'source scope')
        return [*old_files(arm,k),same_key('goals',arm),same_key('native',arm)]
    def pick(batch,rng):
        if 'native'not in state:
            require(batch.n==n and batch.items==expected['inputs'],'bank layout')
            for k in ('native','goals'):
                b=same_key(k,arm).read_bytes()
                require(sha(b)==expected[k],'slot file')
                state[k]=np.frombuffer(b,dtype='<i8').reshape((16384,48))
        step=state['actor'].step-START;row=pre(batch,rng)
        require(0<=step<16384 and np.array_equal(row[:48],state['native'][step]),'changed native clock')
        return orthogonal(row,state['goals'][step],n)
    enabled=read(safe.proof(gate.BASE))['approved']
    with safe.install(),contextlib.ExitStack()as stack:
        if enabled:stack.enter_context(patch.object(training,'step_once',gate.step))
        with patch.object(train,'Fitting',create),patch.dict(train.TX,{LABEL:ROOT}),patch.object(train,'data_files',files),patch.object(train.Batch,'pick',pick):
            train.fit_arm(LABEL,arm)
def report():
    v=read(ROOT/'verified.json');d=read(ROOT/'registration.json')['spec']
    require(v['registration']==digest(ROOT/'registration.json')and v['label']==LABEL,'completion')
    devs=dev.panel();result={};seq=[];prior=None
    reference=proof.sources('A11')
    for n in CUTS:
        tag=LABEL+'-'+str(n);sources=[]
        for side in 'AB':
            m,s,buf,info=train.fetch(ROOT,side,tag,'updates',n)
            a,ref,*_=train.fetch(reference,side,'A11-'+str(n),'updates',n)
            require(m['semantic']==v['records'][tag]['key'] and info==v['records'][tag]['stats'],'result')
            require(s['queue']==ref['queue']and s['counters']==ref['counters'] and train.fingerprint(s['rng'])==train.fingerprint(ref['rng']),'randomness')
            require(all(float(entry['step'])==n for entry in s['adam']['state'].values()),'Adam clocks')
            ident=m['identity']
            require(ident['inputs']==d['order']['inputs'],'tables')
            if prior is None:
                require(ident['initial']==a['identity']['initial'] and ident['parent']==d['parent']==a['identity']['parent']
                    and info['probe']['before']==d['weights'],'initial')
            else:require(ident['initial']==prior[0]and ident['parent']==prior[1],'cursor')
            sources.append((m['semantic'],train.fingerprint(s),sha(buf)))
        require(sources[0]==sources[1],'A/B')
        prior=(sources[0][1],sources[0][0])
        seq.extend(json.loads(z)['indices']for z in buf.splitlines())
        this=dev.one(name(ROOT)[len(name(X))+1:],tag,devs)
        x=dev.one('nominal-effect/offline/AP1','AP1-'+str(n),devs)
        y=dev.one('cross/A11','A11-'+str(n),devs)
        result[str(n)]=dict(fixed=this,ap1_to_fixed=dev.compare(x,this),fixed_to_a11=dev.compare(this,y),scores=[x['score'],this['score'],y['score']],probe=info['probe'])
    data=np.array(seq,dtype='<i8');size=d['order']['size']
    require(data.shape==(16384,96)and sha(data.tobytes())==d['order']['expected']and
       sha(data[:,:48].tobytes())==d['order']['native']and sha((data[:,48:]-size).tobytes())==d['order']['goals'],'exhaustive slot order')
    save(BASE/'verified.json',dict(protocol=v['registration'],results=result,orders=d['order'],updates=len(seq),role=d['role']))
    print(name(BASE),{k:v['scores'] for k,v in result.items()})
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='check':torch.set_num_threads(1);check()
    elif mode=='run':register();safe.PAIR(HERE,ROOT,[]);report()
    elif mode=='report':report()
    else:require(mode in 'AB','arm');run_arm(mode)
