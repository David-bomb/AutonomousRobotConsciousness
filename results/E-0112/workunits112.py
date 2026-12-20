"""M-41. Validate the coverage of each full pass separately. Exact counters everywhere else."""
from scope112 import *
import cutlist112
import refusebudget112 as refusal
import matchedlate112 as original
import numpy as np
import copy
j=original.j
ENTRY=Path(__file__)
BASE=X/'checks/pass-exposure'/digest(ENTRY)[:10]
FULL=('A47','S47','N49','U46')
def expected(k,inputs):
    if k=='U46':
        d=inputs['usage'];t=inputs['labels'];n=d['examples']
        require(n==d['native']+t['rows'] and 0<d['native']<=inputs['native']['rows'] and
                0<d['pairs']*2==t['changed']<=t['rows'],'protection or service panel')
    else:
        require(k in FULL,'not a full pass')
        n=inputs['data']['rows']
        target=inputs['target'].get('original',inputs['target'])
        require(target['counts']['maps']==960 and n>=960,'full map coverage')
        p=inputs['panel']
        shape={'action':[n],'head':[n,627],'index':[n],'q':[n,8],'step':[n],'won':[n]}
        require({name:value['shape']for name,value in p.items()}==shape and inputs['data']['panel']==p,'table length')
    require(type(n)==int and n>0,'nonempty')
    return n
def series(k,root,arm,track):
    limits=j.schedule()[k]['thresholds']
    require(set(track)==set(map(str,limits)),'missing checkpoint')
    previous=None;consumed=0;begin=0;footprints={};bound=None
    for b in limits:
        tag=k+'-'+str(b);path=root/arm/tag
        t=read(path/'contract.json');m,st,tape,extra=j.obtain(path,t)
        rec=track[str(b)]
        require(t['branch']==tag and t['stage']==k and t['start_step']==begin and t['budget']==b and t['unit']=='updates','full budget')
        if previous is not None:require(t['parent']==previous,'stale generation')
        n=expected(k,t['inputs'])
        version=sha(pack(t['inputs']))
        if bound:require(bound==version,'changed panel inside a course')
        bound=version
        require(m['end']==rec['end']==st['counters']==dict(updates=b,draws=b*n) and rec['proof']==j.receipt(m),'release')
        require(st['queue']==dict(i=b,size=n),'cursor')
        seq=[json.loads(line)for line in tape.splitlines()]
        require([z['step']for z in seq]==list(range(begin+1,b+1)) and all(z['range']==[0,n] for z in seq),'incomplete pass')
        acc=hashlib.sha256()
        ids=np.arange(n,dtype='<i8').tobytes()
        for i in range(b):acc.update(ids)
        require(acc.hexdigest()==rec['draws'],'order digest')
        require([int(v['step']) for v in st['adam']['state'].values()]==[b],'real update counter')
        consumed+=n*len(seq);require(consumed==b*n,'exposure accounting')
        footprints[str(b)]=dict(start=begin,stop=b,n=n,rows=consumed,order=rec['draws'],key=m['semantic'],tape=sha(tape))
        begin=b;previous=m['semantic']
    return dict(records=footprints,full_passes=begin,table=n,examples=consumed,inputs=bound)
def equal(k,left,right):
    for field in ('groups','updates'):
        require(left.get(field)==right.get(field),'not equal '+field)
    require('updates'in left and 'updates'in right,'counter')
    if k not in FULL:require(left.get('draws')==right.get('draws'),'not equal draws')
def compare(k,actual,res,track,root,arm='hist'):
    left,right=actual[0],res[0];equal(k,left['end'],right['end'])
    out=dict(phase=k,main=left['end'],conditional=right['end'],type='full-table' if k in FULL else 'fixed draws or fixed groups')
    if k in FULL:
        home=j.WAY/k;book=read(home/'verified.json')
        require(book['proof']==j.receipt(left),'main')
        one=series(k,home,'A',book['track'])
        two=series(k,root,arm,track)
        require(one['full_passes']==two['full_passes']==left['end']['updates'] and
                two['records'][str(two['full_passes'])]['key']==right['semantic'],'exposure')
        out.update(left=one,right=two,difference=two['examples']-one['examples'])
    return out
def test():
    j.cpu_only()
    path=refusal.BASE/'verified.json';before=read(path)
    require(digest(refusal.OLD)==before['original'] and before['different_labels']=='not equal draws','refusal missing')
    proof={};sources=[path,refusal.ENTRY,ENTRY,refusal.OLD,Path(j.__file__),X/'shape112.py',X/'teach112.py',X/'late-plan/schedule.json']
    for k in ('A47','S47','N49','U46'):
        root=j.uref() if k=='U46' else X/'checks/shapes'/digest(X/'shape112.py')[:10]/k
        sig=read(root/'verified.json')
        require(sig['registration']==digest(root/'registration.json'),'control '+k)
        track=sig['track'if k=='U46'else'report']
        proof[k]=series(k,root,'hist',track)
        sources.append(root/'verified.json')
    for who in ('R48','W48'):
        p=X/'checks/returns-origin'/digest(X/'origin112.py')[:10]/who;stamp=p/'verified.json'
        require(before['files'][who]==digest(stamp),'original measurement')
        source=read(stamp)['data']['N49']
        proof[who]=series('N49',p,'hist',source['track'])
        sources.append(stamp)
    a,b=before['saved']['R48'],before['saved']['W48']
    equal('N49',a,b)
    require(a['draws']!=b['draws'] and proof['R48']['table']==proof['N49']['table'] and
            proof['R48']['examples']==a['draws'] and proof['W48']['examples']==b['draws'],'actual exposures')
    refused=[]
    def reject(tag,f):
        try:f()
        except (ValueError,KeyError):refused.append(tag)
        else:raise ValueError('accepted '+tag)
    reject('fixed pack',lambda:equal('T46',a,b))
    reject('update count',lambda:equal('N49',a,dict(b,updates=15)))
    reject('group count',lambda:equal('R46',dict(a,groups=8),dict(a,groups=9)))
    for field in ('draws','proof','end','missing'):
        v=copy.deepcopy(source['track']);d=v['16']
        if field=='draws':d['draws']='0'*64
        elif field=='proof':d['proof']['key']='0'*64
        elif field=='end':d['end']['draws']-=1
        else:v.clear()
        reject('changed '+field,lambda:series('N49',p,'hist',v))
    vals=read(p/'hist/N49-16/contract.json')['inputs']
    for field in ('head','step','maps'):
        doc=copy.deepcopy(vals)
        if field=='maps':doc['target']['counts']['maps']=959
        else:doc['panel'][field]['shape'][0]-=1
        reject('bad '+field,lambda:expected('N49',doc))
    h=j.pin(BASE,dict(test='Saved releases only. Verify each step, map/row dimensions, order hashes, Adam and totals.',refused=refused),sources)
    print(name(BASE),save(BASE/'verified.json',dict(registration=h,examples=proof,negative=refused)),{k:v['examples']for k,v in proof.items()},len(refused))
if __name__=='__main__':test()
