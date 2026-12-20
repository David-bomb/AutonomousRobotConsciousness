"""H-19. Count actual appearances of rows added after 720896, in signed update batches.
Counts direct use, including repeats. Exposure through a teacher is a different question.
"""
from scope112 import *
import numpy as np,functools,collections,zlib
import reissue112 as chk
HERE=Path(__file__)
OUT=X/'checks/quartet-use'/digest(HERE)[:10]
DRAWS=X/'checks/draw-sequences'/digest(X/'drawproof112.py')[:10]
def verified(root):
    d=read(root/'verified.json')
    require(d['registration']==digest(root/'registration.json'),'signature')
    return d
@functools.lru_cache(None)
def axis(folder,kind):
    c=verified(folder);a,b=[folder/s/kind for s in 'AB']
    f=a/'bank.json';sig=digest(f);require(sig==digest(b/f.name),'manifest')
    spec=read(f);idx=[]
    for i,rec in enumerate(spec['shards']):
        n=f'{i:03}.npz'
        require(digest(a/n)==digest(b/n)==rec['file'],'orientation bytes')
        with np.load(a/n,allow_pickle=False)as data:
            idx.append(8*data['parent' if kind=='native' else 'task'].astype('int64')+data['orientation'])
    full=np.concatenate(idx);order=spec['ordered']
    require(len(order)==spec['tasks'] and len(full)==spec['states'] and np.all(full[:-1]<=full[1:]) and
        np.array_equal(np.unique(full),np.arange(8*len(order))),'row order')
    return sig,order,full
@functools.lru_cache(None)
def added(kind):
    current=X/'experience'
    early=X/('native-cut' if kind=='native' else 'nominal-goals')
    v=verified(current)['detail'];s0,m0,o0=axis(early,kind);s1,m1,o1=axis(current,kind)
    require(verified(early)['detail']['before']['file']==s0 and s1==v[kind]['file'],'source hash')
    extra={t[0]for t in m1}-{t[0]for t in m0}
    require(len(extra)==len(m1)-len(m0) and [r for r in m1 if r[0]not in extra]==m0,'initial order')
    if kind=='native':require(extra==set(v['native_extra']['added']),'first quartets')
    if kind=='goal':
        new_parents={r[1] for r in m1 if r[0]in extra}
        require(len(extra)==v['extra']['new_rows'] and new_parents.isdisjoint(r[1]for r in m0),'same parent')
    return s1,m1,o1,extra
def exposure(k):
    provider=k.startswith(('elite-','goal-count-','own-native-'))
    root=X/'preparations'/k if provider else (X/'nominal-effect/offline'/k if 'P'in k else X/'cross'/k)
    doc=verified(root);f=DRAWS/(k+'.json');receipt=read(f)
    require(receipt['registration']==doc['registration'] and receipt['check']==digest(X/'drawproof112.py'),'verified draws')
    bank=receipt['inputs'];dims=receipt['sizes']
    sign={};points={};selected={};ids={}
    for kind,j in [('native',0),('goal',-1)]:
        h,order,idx,extra=added(kind)
        if kind=='goal'and 'goal_n'not in dims:continue
        used=bank[j]==h
        require(used==((k[1 if kind=='native'else 2]=='1')if not provider else True),'label')
        sign[kind]=used
        if not used:continue
        require(len(idx)==dims[kind+'_n'],'state count')
        offset=0 if kind=='native' else dims['native_n']
        subset=np.asarray([t[0]in extra for t in order],dtype=bool)
        selected[kind]=(idx,subset,order,offset)
        ids[kind]={t:np.zeros(8,dtype='int64')for t in extra}
    for key,code in receipt['batches'].items():
        seal,m,txt=chk.paired_read(root,key)
        require(seal['key']==code['key'] and m['identity']['inputs']==bank,'training receipts')
        ix=np.array([json.loads(l)['indices'] for l in txt.splitlines()],dtype='<i8')
        require(ix.shape==(code['end']-code['begin'],96) and sha(ix.tobytes())==code['manifest'],'draw bytes')
        detail={}
        for kind,(idx,sub,order,offset)in selected.items():
            present=(ix>=offset)&(ix<offset+len(idx));obs=idx[ix[present]-offset]
            keep=sub[obs//8];affected=np.zeros_like(ix,dtype=bool);affected[present]=keep
            batches=np.flatnonzero(affected.any(axis=1))
            detail[kind]=dict(first=int(batches[0])+code['begin']+1 if len(batches)else None,
                 affected_batches=len(batches),pool_draws=int(present.sum()),additional=int(keep.sum()))
            hits=np.bincount(obs[keep],minlength=len(order)*8).reshape(-1,8)
            for i in np.flatnonzero(sub):ids[kind][order[i][0]]+=hits[i]
        points[key]=detail
    totals={};items={}
    for kind,cells in ids.items():
        items[kind]={k:v.tolist()for k,v in cells.items()}
        totals[kind]=dict(added=len(cells),observed=sum(bool(np.any(v))for v in cells.values()),
                          views=sum(int(np.count_nonzero(v))for v in cells.values()),
                          draws=sum(int(v.sum())for v in cells.values()))
        require(totals[kind]['draws']==sum(t[kind]['additional']for t in points.values()),'conservation')
    meta=dict(check=digest(HERE),reader=digest(Path(chk.__file__)),draws=digest(f),registration=doc['registration'],
       direct=sign,totals=totals,thresholds=points,orientations=items,
       scope='Only original rows added by missing quartets, not descendants, secondary teacher choices, or gradients.')
    save(OUT/(k+'.json'),meta)
    print(name(OUT),k,sign,totals,flush=True)
if __name__=='__main__':
    for label in sys.argv[1:]:exposure(label)
