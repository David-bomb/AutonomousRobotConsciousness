"""Prespecified end-to-end fixed GRPO group count control. Never swap parents between arms."""
from final110 import *
from restricted110 import validate_adam
import fit110,online110,views110
EXTRA=('oldg','newg')
def group_targets(k):
    return [read(oldfile(orig(k,b)/'summary.json'))['groups'] for b in thresholds(k)]
def reuse(k,a):
    if k=='S38':return a[:-1] if a in EXTRA else a
    if a=='oldg' and k in ('R39','L38'):
        rec=read(BR/'R39-old/closed.json')['points']['4096']
        check(group_targets('R39')==[rec['end']['groups']]==[58] and rec['end']['updates']==116,'R39 alias')
        return 'old'
    return a
initial=donor
def chosen(k,a):return initial(k,reuse(k,a))
def activate():
    online110.donor=fit110.donor=views110.donor=chosen
def online_groups(e,k,a):
    t=e.torch
    c=course_of(e,k,a)
    spec=plan(e,c)
    label=spec['label']
    home=BR/label
    groups=group_targets(k)
    spec.update(group_targets=groups,track='Same full group counts and flushes as archived. Thresholds identify source points, commands vary.')
    spec['sources']['align110.py']=digest(Z/'align110.py')
    spec['sources']['restricted110.py']=digest(Z/'restricted110.py')
    key=bind(home/'registration.json',spec)
    l=init(e,c)
    h={}
    def capture():return frozen_buffer(encode(snapshot(e,l,c,h)),t)
    states=[capture()]
    tapes=[]
    cuts=[]
    for bound in groups:
        rows=[]
        while c.q.i<bound:
            c.batch=min(16,bound-c.q.i)
            rows.append(block(e,l,c,h,10**10))
        require_strict(t)
        check(c.q.i==bound and l.updates==2*bound,'group budget')
        validate_adam(l,c)
        states.append(capture())
        tapes.append(b''.join(rows))
        cuts.append(l.commands)
    bind(home/'budgets.json',dict(groups=groups,commands=cuts,labels=c.steps))
    store=Store(home/'generations',label,key,cuts,width=c.width)
    if (home/'generations').exists():
        store.recover()
        check(not store.rejected,'incomplete control')
        for i,f in enumerate(store.frames):
            check(parts(states[i])==f.receipt['parts'] and (f.folder/'groups.jsonl').read_bytes()==([b'']+tapes)[i],'rebuild')
    for s,buf,b in list(zip(states,[b'']+tapes,[cuts[0]]+cuts))[len(store.frames):]:
        store.commit(s,buf,b)
    head=store.recover()
    check(not store.rejected and len(store.frames)==len(states),'control chain')
    points={}
    for b,f in zip(c.steps,store.frames[1:],strict=True):
        st=decode((f.folder/'state.pt').read_bytes(),f.receipt)
        l.net.load_state_dict(st['net'])
        out=dev(t,e.course,l.net,label,b,f.folder,f.key,f.end)
        points[b]=dict(key=f.key,parts=f.receipt['parts'],state=f.receipt['file'],end=f.end,prefix=f.receipt['prefix'],**out)
        print(label,b,f.end,out['dev'],flush=True)
    bind(home/'closed.json',dict(key=head.key,registration=key,points=points,actual=cuts))
def frozen_buffer(raw,t):return t.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
def main_control():
    activate()
    e=runtime(setup(True))
    for k in nodes:
        for a in EXTRA:
            if reuse(k,a)!=a or (BR/(k+'-'+a)/'closed.json').exists():continue
            if online(k):
                random.seed(seed(k))
                np.random.seed(seed(k))
                online_groups(e,k,a)
            else:fit(e,k,a,early if k in ('L38','D43','W44','W45') else create)
        if sys.argv[1:]==[k]:break
if __name__=='__main__':
    from early110 import prepare as early
    main_control()
