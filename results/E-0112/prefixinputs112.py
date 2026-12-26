"""M-47. Admit one declared archive member to the supplementary pre-fit snapshot.
No change to the training runner, its nine exposure definitions, the original ledger or the global file filters.
"""
from scope112 import *
import cutlist112
import progressive112 as track
from unittest.mock import patch
ENTRY=Path(__file__)
OUT=X/'checks/frontier-input'/digest(ENTRY)[:10]
COUNT=8631502
REL='E-0103/family-frontier/train.json'
FILE=R/REL
HASH='de3662ad388af196c493e6ebf2e8d51c5e0527d5ee32081e6e5ae178ef6b73e5'
disk=track.disk
KEYS={track.ENTRY:'e299d1b4a73dd23477287c25447d4048553e9641f64caa2df23ccec4f38cda5d',
      disk.ENTRY:'5adedde2f7d1792b75bbb7f62c4c66223afd1e2c97ff0bdb19d682abbd93bf13',
      A/'seal.json':'c0ca4156a3c6434ac24b4356f33587583272f8d5667b918c331e0c5f1750cb1f',
      A/'manifest.json':'203ad568a66c0dbd472917a2163287ef1d96ab2790877036d0e094b5ee5eca90',
      track.work.BASE/'joint/registration.json':'9423fab17e560ef69e25a2a678e87627ad1b0a34c6ac3ab9814eee64bd400158'}
def allowed(p,h,n):
    require(p==FILE and name(p)=='results/'+REL and tuple(p.parts)==tuple(FILE.parts),'specific file only')
    require(h==HASH and n==COUNT,'size or hash')
    require(permitted(p) and not cutlist112.forbidden(p),'restricted')
def negative():
    refused={}
    for k,p in [('adjacent',FILE.with_name('other.json')),('different',F/'service-skills-v1/train.json'),
             ('sibling',FILE.parent/'more/train.json'),('renamed',FILE.with_name('TRAIN.json')),
             ('dotdot',FILE.parent/'../family-frontier/train.json')]:
        try:allowed(p,HASH,COUNT)
        except ValueError as ex:refused[k]=str(ex)
        else:raise ValueError(k)
    for k,h,n in [('hash','1'*64,COUNT),('truncated',HASH,COUNT-1),('extra',HASH,COUNT+1)]:
        try:allowed(FILE,h,n)
        except ValueError as ex:refused[k]=str(ex)
        else:raise ValueError(k)
    return refused
def preflight():
    for f,h in KEYS.items():require(digest(f)==h,'registration '+name(f))
    require(read(A/'seal.json')['manifest']==KEYS[A/'manifest.json'],'archive ledger')
    item=read(A/'manifest.json')['files'][name(FILE)]
    allowed(FILE,item['sha256'],item['size'])
    releases={}
    root,_=track.ordered()
    for path in (track.j.RECHECK/'L38',track.m.OLD,root):
        reg=path/'registration.json';proof=path/'verified.json';h=digest(reg)
        require(read(proof)['registration']==h,'prior release')
        allowed(FILE,read(reg)['source'][name(FILE)],COUNT)
        releases[name(reg)]=dict(registration=h,terminal=digest(proof))
    denied={}
    for f in set(track.CODES):
        try:disk.safe(f)
        except ValueError as e:denied[name(f)]=str(e)
    require(denied=={name(FILE):'data scope '+name(FILE)},'unexpected discrepancy')
    original=disk.ORIGINAL.copy()
    with patch.object(disk,'ORIGINAL',[*original,REL]):
        disk.safe(FILE);allowed(FILE,digest(FILE),FILE.stat().st_size)
        for f in set(track.CODES):disk.safe(f)
        for k in ('other.json','extra.csv'):
            try:disk.safe(FILE.with_name(k))
            except ValueError as ex:require(str(ex)=='data scope '+name(FILE.with_name(k)),'unexpected')
            else:raise ValueError(k)
    require(original==disk.ORIGINAL,'restore')
    return dict(driver=digest(ENTRY),original=denied,negative=negative(),archive=item,releases=releases,
            evidence={name(f):h for f,h in KEYS.items()},neighbors_rejected=2,
            scope='One read-only signed member for pre-fit copy. No changes to training, evaluation or archive v1.')
def main(mode):
    require(mode in ('check','snapshot','verify'),'mode')
    spec=preflight();reg=OUT/'registration.json'
    if mode=='check':
        print(name(OUT),save(reg,spec),spec['original'],len(spec['negative'])+2,flush=True)
        return
    require(read(reg)==spec,'check before snapshot')
    plan=track.BASE/'registration.json';ledger=track.BASE/'before.json'
    if mode=='snapshot':
        require(not plan.exists() and not ledger.exists(),'already prepared')
        original=disk.ORIGINAL.copy()
        with patch.object(disk,'ORIGINAL',[*original,REL]):
            track.begin()
        require(disk.ORIGINAL==original,'local scope only')
    b=read(ledger);items=b['files']
    require(items[name(FILE)]=={'bytes':COUNT,'sha256':HASH},'input copy')
    require(track.master()==digest(plan) and read(plan)['source'][name(ledger)]==digest(ledger),'snapshot registration')
    for f,z in items.items():
        p=D/f
        if p==FILE:allowed(p,z['sha256'],z['bytes'])
        else:disk.safe(p)
        dest=track.BASE/'files'/z['sha256'];disk.safe(dest)
        require(not os.path.samefile(p,dest) and p.stat().st_size==dest.stat().st_size==z['bytes'] and
                digest(p)==digest(dest)==z['sha256'],'pre-fit copy '+f)
    for k in track.SOURCES:require(read(track.BASE/'anchors'/(k+'.json'))==track.anchor_report(k),k)
    result=dict(registration=digest(reg),plan=digest(plan),before=digest(ledger),entries=len(items),unique=b['objects'],
        anchor_count=len(track.SOURCES),states=sum(1 for f in items if f.endswith('/state.pt')),
        distinct_bytes=sum({v['sha256']:v['bytes'] for v in items.values()}.values()))
    print(name(OUT),save(OUT/'verified.json',result),result,flush=True)
if __name__=='__main__':main(sys.argv[1])
