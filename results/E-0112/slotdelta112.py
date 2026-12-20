"""H-19. Separate direct new tasks from shifts among the common tasks in matching draw positions."""
from quartetuse112 import *
import quartetuse112 as q
SCRIPT=Path(__file__)
SITE=X/'checks/draw-shifts'/digest(SCRIPT)[:10]
PAIRS=[('WP','W1'),('A0P','A01'),('A1P','A11'),('APP','AP1'),('AP0','A10'),('APP','A1P'),('AP1','A11')]
@functools.lru_cache(None)
def identify(kind,code):
    if code=='0':
        base=X/'historical-experience';manifest=base/kind/'bank.json'
        f=read(manifest);h=digest(manifest)
        require(verified(base)[kind]['file']==h,'prior bank')
        sizes=[]
        for i,rec in enumerate(f['shards']):
            p=manifest.parent/f'{i:03}.npz'
            require(digest(p)==rec['file'],'changed control')
            with np.load(p,allow_pickle=False)as data:
                sizes.append(8*data['parent' if kind=='native' else 'task'].astype('int64')+data['orientation'])
        items=f['ordered'];idx=np.concatenate(sizes)
    else:
        folder=X/('experience' if code=='1' else 'native-cut' if kind=='native' else 'nominal-goals')
        h,items,idx=axis(folder,kind)
    require(np.array_equal(np.unique(idx),np.arange(len(items)*8))and np.all(idx[1:]>=idx[:-1]),'axis')
    offsets=np.flatnonzero(np.r_[True,idx[1:]!=idx[:-1],True])
    return h,items,idx,offsets
def expose(k):
    root=X/('cross' if 'P'not in k else'nominal-effect/offline')/k
    p=DRAWS/(k+'.json');z=read(p)
    require(z['check']==digest(X/'drawproof112.py')and z['registration']==verified(root)['registration'],'certified')
    seq=[];first=None;meta=[]
    for t,b in sorted(z['batches'].items(),key=lambda x:x[1]['end']):
        v,m,lines=chk.paired_read(root,t)
        require(v['key']==b['key']and m['identity']['inputs']==z['inputs'],'receipt')
        x=np.array([json.loads(l)['indices'] for l in lines.splitlines()],dtype='<i8')
        require(x.shape==(b['end']-b['begin'],96) and sha(x.tobytes())==b['manifest'],'draw bytes')
        if first is None:first=b['begin']+1
        seq.append(x);meta.append(b['end'])
    y=np.concatenate(seq,axis=0);n=0;data={}
    for i,kind in enumerate(('native','goal')):
        if k.startswith('W')and i:break
        h,items,idx,bounds=identify(kind,k[1+i]);require(z['inputs'][i]==h and z['sizes'][kind+'_n']==len(idx),'row')
        values=(y if k.startswith('W')else y[:,48*i:48*(i+1)])-n
        require(np.all((values>=0)&(values<len(idx))),'order')
        v=idx[values];data[kind]=(items,v//8,v%8,values-bounds[v],np.diff(bounds))
        n+=len(idx)
    return data,first,meta
def compare(a,b):
    lhs,first,x=expose(a);rhs,later,y=expose(b)
    require(first==later and x==y,'budgets')
    result={}
    for kind,(old,u,ur,ui,ulen)in lhs.items():
        new,v,vr,vi,vlen=rhs[kind]
        tasks={r[0]:i for i,r in enumerate(new)};parents={r[1]:i for i,r in enumerate(new)}
        join=np.array([tasks[r[0]]for r in old])
        require([new[i]for i in join]==old and np.array_equal(ulen.reshape(-1,8),vlen.reshape(-1,8)[join]),'common order or length')
        pid=np.array([parents[r[1]]for r in new]);opid=pid[join]
        same=join[u]==v;newonly=~np.isin(v,join);match=same&(ur==vr)&(ui==vi);other=~same&~newonly
        require(np.all((newonly.astype('int')+other+match+(same&~match))==1),'partition')
        first_row=np.flatnonzero((~match).any(axis=1))
        m=dict(positions=u.size,additional=int(newonly.sum()),different_common_task=int(other.sum()),
               same_task_position_shift=int((same&~match).sum()),identical=int(match.sum()),
               same_parent=int((opid[u]==pid[v]).sum()),batches_with_changes=int(len(first_row)),
               first_change=first+int(first_row[0]) if len(first_row)else None)
        if len(new)!=len(old):
            directly=read(q.OUT/(b+'.json'))
            require(m['additional']==directly['totals'][kind]['draws'],'direct draw count')
        result[kind]=m
    stamp=save(SITE/(a+'--'+b+'.json'),dict(a=a,b=b,budgets=x,stats=result,
      judges=[digest(p) for k in (a,b) for p in (q.DRAWS/(k+'.json'),q.OUT/(k+'.json'))],
      scope='Matching drawn positions, by stable task, orientation and time index. No attribution of gradient to a single map.'))
    print(a,b,result,flush=True)
    return stamp
if __name__=='__main__':
    mode=sys.argv[1];require(mode in ('early','all'),'mode')
    cases=PAIRS[:3] if mode=='early' else PAIRS
    tests={a+'--'+b:compare(a,b) for a,b in cases}
    save(SITE/(mode+'.json'),dict(reports=tests,tool=digest(SCRIPT),helpers=[digest(Path(p.__file__)) for p in [q,chk]]))
