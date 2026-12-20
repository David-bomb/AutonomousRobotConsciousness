"""VH-01 and M-03. Account for every archived action. All inputs are sealed dev records, no inference.
Only the prefix through the first unequal action has a common decision context.
"""
from scope112 import *
from collections import Counter
HERE=Path(__file__)
OUT=X/'checks/terminal-comparison'/digest(HERE)[:10]
BOOK=X/'checks/live-chain'/digest(X/'chainbook112.py')[:10]
FROZEN=X/'checks/frozen'/digest(X/'freeze112.py')[:10]
LATE=X/'late'
def difference(a,b):
    n=min(len(a),len(b))
    first=next((i for i in range(n)if a[i]!=b[i]),n)
    same=sum(u==v for u,v in zip(a,b))
    require(first<=same<=n,'overlap')
    return dict(common_prefix=first,position_equal=same,position_unequal=n-same,
                left_only=len(a)-n,right_only=len(b)-n,first=first+1 if a!=b else None)
def records(path,key):
    require(digest(path)==key,'frozen dev receipt')
    rows=read(path);names={r['name']:r for r in rows}
    require(len(rows)==len(names)==100 and all(n.startswith('e18-dev-')for n in names),'E-0018 panel')
    for r in rows:
        require(len(r['commands'])==r['steps']>0 and r['success']==(r['status']=='SUCCESS'),'terminal')
    return names
def summary(a,b,path):
    require(set(a)==set(b),'panel')
    data={};tot=Counter();groups=Counter();swaps=Counter()
    gained=[];lost=[]
    for n in sorted(a):
        l=a[n];r=b[n]
        x=l['commands'];y=r['commands']
        comp=difference(x,y)
        pre=comp['common_prefix']
        if x!=y:
            require(pre<min(len(x),len(y)),'terminal discrepancy without an action change')
            swaps[x[pre]+'>'+y[pre]]+=1
        else:
            require(all(l[k]==r[k] for k in ['steps','status','services','bumps','repairs','refuels','actual_return','success']),'same actions changed outcome')
        tot.update({k:v for k,v in comp.items()if k!='first'})
        tot.update(left_actions=len(x),right_actions=len(y),exact=x==y,first_changed=pre==0,
            left_wins=l['success'],right_wins=r['success'],common_wins=l['success']and r['success'])
        if l['success']!=r['success']:(lost if l['success']else gained).append(n)
        groups[l['status']+'>'+r['status']]+=1
        data[n]=dict(comparison=comp,hashes=[sha(x.encode()),sha(y.encode())],
                     next_pair=[x[pre],y[pre]] if x!=y else [],status=[l['status'],r['status']])
    paired=tot['position_equal']+tot['position_unequal']
    require(all(paired+tot[k+'_only']==tot[k+'_actions'] for k in ('left','right')),'positions')
    require(tot['exact']+sum(swaps.values())==100 and tot['right_wins']==tot['common_wins']+len(gained)
         and tot['left_wins']==tot['common_wins']+len(lost),'outcomes')
    return dict(totals=tot,first_swaps=swaps,transitions=groups,gained=gained,lost=lost,records=save(path,data))
def old(k):
    spec=read(X/'dependencies.json')['main'][k];w=D/spec['path']
    require(digest(w)==spec['weight'],'serialized weights '+k)
    return records(w.parent/'dev/rides.json',spec['dev']['tape'])
def local(arm):
    p=X/'local'/arm
    r=read(p/'closure.json')
    reg=digest(p/'registration.json')
    good=[]
    for mark in p.glob('gen-*/COMMIT'):
        d=mark.parent;m=read(d/'receipt.json')
        if digest(d/'receipt.json')==mark.read_text('ascii').strip() and m['semantic']==r['key']:
            require(m['identity']['registration']==reg and m['end']==r['counters'] and m['weights']==r['summary']['weights'],'wrong generation')
            for k,f in [('state','state.pt'),('extra','extra.json'),('tape','tape.bin')]:
                require(digest(d/f)==m[k],k)
            good.append(m)
    require(len(good)==1,'local proof')
    return records(p/'dev.json',r['summary']['tape']),good[0]
def tests():
    for a,b,expect in [('000','000',(3,3,0,0,0,None)),('103','100',(2,2,1,0,0,3)),('201','1011',(0,2,1,0,1,1)),
                       ('301122','311',(1,2,1,3,0,2)),('101','10',(2,2,0,1,0,3))]:
        require(tuple(difference(a,b).values())==expect,'alignment '+a)
def live(tag):
    d=LATE/tag;report=read(d/'verified.json')
    both=[]
    for s in 'AB':
        require(report==read(d/s/'done.json') and digest(d/'registration.json')==report['registration'],'pair '+tag)
        both.append(records(d/s/'dev.json',report['dev']['tape']))
    require(both[0]==both[1],'paired commands '+tag)
    return both[0]
def main(mode):
    tests()
    require(mode in ('control','live','variant'),'mode')
    start=old('E50');ref=old('M1')
    exact,h=local('M1-pre')
    evidence=e(110)/'runs/M1-hist/closed.json';prior=read(evidence)['points']['1024']
    require(h['parts']==prior['parts']and h['state']==prior['state']and h['end']==prior['end'],'old replay')
    require(ref==exact==start and sum(r['steps']for r in ref.values())==9975,'reference')
    root=OUT/mode
    notes=dict(code=digest(HERE),protocol=digest(X/'dependencies.json'),old_control=digest(evidence),
        reference_parts=prior['parts'],reference_end=prior['end'],budget=1024,
        rule='same index after divergence is descriptive only. prefix excludes the first unequal action. E-0110 exact control provides six section fingerprints. State file SHA and tensor fingerprints are distinct.')
    if mode=='control':target=exact;before=start
    else:
        f=read(FROZEN/'verified.json')
        require(f['terminal']==digest(LATE/'terminal.json')and f['paired']==digest(LATE/'M1/paired.json'),'M1 frozen')
        notes['frozen']=digest(FROZEN/'verified.json')
        if mode=='live':
            target=live('M1');before=live('E50')
            ledger=read(BOOK/'M1.json');m=ledger['actors']['M1']
            require(ledger['sources']['late/M1']['terminal']==digest(LATE/'M1/verified.json') and
                m['parent']==ledger['actors']['E50']['key'] and m['budget']==1024,'actor proof')
            phases=read(LATE/'terminal.json')['phases'];info=read(LATE/'M1/verified.json')
            require(m['weights']==info['dev']['weights'] and info['proof']['key']==m['key'],'identity')
            require(set(prior['parts'])==set(m['parts']),'section keys')
            notes.update(book=digest(BOOK/'M1.json'),current_parts=m['parts'],end=m['end'],
                tensor_change=phases['M1']['delta'],same_weights=h['weights']==m['weights'],
                matching_parts={k:v==m['parts'][k]for k,v in prior['parts'].items()})
        else:
            target,m=local('M1-expanded');before=start
            require(m['end']['groups']==h['end']['groups']==18 and m['end']['updates']==h['end']['updates']==36,'equal work')
            notes.update(condition='only a conditional mask comparison from archived E50 at fixed group count',end=m['end'],
                registration=digest(X/'local/M1-expanded/registration.json'))
    notes.update(archive_to_target=summary(ref,target,root/'archive.json'),parent_to_target=summary(before,target,root/'parent.json'))
    if mode=='live':
        pair=read(LATE/'terminal.json')['comparison'];new=notes['archive_to_target']
        require(pair['identical']==new['totals']['exact'] and pair['common']==new['totals']['common_wins']
           and all(sorted(pair[k])==new[k] for k in ('gained','lost')),'independent change counts')
    save(root/'verified.json',notes)
    print(name(root),{k:dict(notes[k]['totals'])for k in ('archive_to_target','parent_to_target')})
if __name__=='__main__':main(sys.argv[1])
