"""M-33. Exact reconstruction before a single-supplier intervention. Train bank only."""
from scope112 import *
import cutlist112
import llarchive112 as ar,replay112 as rep,cross112 as tx,materials112 as mat
import zlib, numpy as np
ENTRY=Path(__file__);BASE=X/'checks/llds-transfer-data'/digest(ENTRY)[:10]
MAN=ar.BASE/'manifest.json'
def contract():
    require(digest(MAN)=='e205f0868035d30f3bd5dcad185fd0c3e4d396ef893d2b14cb55606789430797','archive mismatch')
    return dict(bound={name(p):digest(p) for p in (ENTRY,ar.ENTRY,MAN,ar.CHANGE,Path(rep.__file__),Path(mat.__file__),Path(cutlist112.__file__),Path(tx.__file__))},
          change='replace LLDS PPO only, keep same R2 supplement, other 83 suppliers, seed and goal bank',
          stages=['W1 8192','A11 24576 natural','A11 24576 retain goal positions if different','R28/R34 65536 natural'])
def arm(which):
    src=tx.PACKED/which
    _,receipt=mat.bundle(tx.PACKED,which)
    layout,_=mat.bundle(mat.LAYOUT,which)
    native=rep.native_input(layout['family']['native'])
    require(receipt==read(tx.PACKED/'verified.json') and digest(src/'selected.z')==receipt['detail']['data'],'selected data')
    old=json.loads(zlib.decompress((src/'selected.z').read_bytes()))['native']
    d=read(ar.CHANGE)['comparison']
    require(sha(pack(old))==d['old'] and len(old)==278,'bank before')
    update=dict(old);patches={}
    for t,(x,y) in d['impact'].items():
        require(x==old[t] and y['commands']!=x['commands'] and x['name']==y['name']==native[t]['name'],'replacement changed')
        update[t]=y
        patches[t]=dict(name=x['name'],before=x['steps'],after=y['steps'],position=sorted(old).index(t))
    require(sha(pack(update))==d['dynamic']==d['fixed'] and len(patches)==2,'new bank')
    ctrl=BASE/'control'/which;test=BASE/'bank'/which
    reference=rep.pack_bank(ctrl,native,native,old,False)
    require(reference==receipt['detail']['native'] and reference['file']==digest(src/'native/bank.json'),'control reconstruction')
    target=rep.pack_bank(test,native,native,update,False)
    require(target['states']==reference['states']-24 and target['tasks']==reference['tasks'],'state counts')
    a=read(ctrl/'native/bank.json');b=read(test/'native/bank.json')
    require(a['ordered']==b['ordered'],'task order')
    unchanged=0;changed=0;affected=[]
    for i,(l,r) in enumerate(zip(a['shards'],b['shards'],strict=True)):
        file=f'native/{i:03}.npz'
        require(l['file']==digest(ctrl/file)==digest(src/file) and r['file']==digest(test/file) and l['tasks']==r['tasks'],'old and new packing')
        if not set(l['tasks']).intersection(patches):
            require(l['file']==r['file'],'changed unrelated shard')
            unchanged+=l['states'];continue
        affected.append(i)
        with np.load(ctrl/file,allow_pickle=False) as left,np.load(test/file,allow_pickle=False) as right:
            require(set(left.files)==set(right.files)=={'grids','geometry','local','action','orientation','parent','reward'},'schema')
            p=[v['position'] for v in patches.values()]
            m=~np.isin(left['parent'],p);n=~np.isin(right['parent'],p)
            for k in left.files:
                require(np.array_equal(left[k][m],right[k][n]),'unaltered transitions '+k)
            unchanged+=int(m.sum());changed+=int((~m).sum())
            for key,bank in [('before',left),('after',right)]:
                for t in set(l['tasks']).intersection(patches):
                    row=patches[t];m1=bank['parent']==row['position']
                    require(np.array_equal(np.bincount(bank['orientation'][m1]),np.full(8,row[key])),'orientation')
    require(unchanged+changed==reference['states'] and changed==8*(23+62),'bank completeness')
    return dict(reference=reference,native=target,goal=receipt['detail']['goal'],affected=affected,unchanged=unchanged,changed=changed,patches=patches)
def verified():
    m=read(BASE/'verified.json')
    require(m['registration']==digest(BASE/'registration.json') and contract()==read(BASE/'registration.json'),'registration')
    for s in 'AB':
        require(m['data']==read(BASE/(s+'.json')) and m['data']['native']['file']==digest(BASE/'bank'/s/'native/bank.json'),'data')
    return m['data']
def run():
    ar.main('check')
    r=save(BASE/'registration.json',contract())
    a=arm('A');save(BASE/'A.json',a)
    b=arm('B');save(BASE/'B.json',b)
    require(a==b,'A/B')
    h=save(BASE/'verified.json',dict(data=a,registration=r))
    print(name(BASE),h,verified(),flush=True)
if __name__=='__main__':run()
