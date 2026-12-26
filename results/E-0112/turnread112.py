"""H-33: bind the three bank locators to the new signed S38 input. All old scripts remain byte-identical.
Record both the legacy reader hash (shared schema) and this revision's resolution manifest.
"""
from scope112 import *
import cutlist112
import turnadmit112 as accept,studentproof112 as learner,sideorigin112 as origin,skip112 as omitted,stagereads112 as flow
from unittest.mock import patch
import inspect,collections
ENTRY=Path(__file__);BASE=X/'checks/turn-resolution'/digest(ENTRY)[:10];LOC=BASE/'binding.json'
ACCESS=BASE/'access';ROOT=accept.TARGET;ST=accept.STUDENT
# Only hash-pinned local functions, with exact and count-checked substitutions. No execution of data fields.
PATCHES=[
 (learner.sampler,'587c9945f5f49f19e929fa02fa877dcb797b4e3b12cfbae48e63b7c5bca85962',
     [("(X/'native-direct',X/'side')","(X/'native-rotation',)")]),
 (origin.run,'3b7a80097d428db2467af92a7aa2bbe4c9c49ae04831d25b94b6ff3b6a0e4d42',
     [("(X/'side',X/'native-direct')","(X/'native-rotation',)"),
      ("split=read(X/'side/A/result.json')","split=read(support/'A/result.json')"),
      ("c.get('method')=='native-first-only'","c.get('method') in ('native-first-only','rotation-first-only')"),
      ("labels.append('direct')","labels.extend(['direct',c['method']])")]),
 (omitted.run,'a2053cfd9cd75cfb3fc4d07874395a6dafc5b189a011d7ee80bf21b915878a94',
      [("(X/'side',X/'native-direct')","(X/'native-rotation',)")])]
def build():
    edits={};functions=[]
    for f,h,changes in PATCHES:
        path=Path(f.__code__.co_filename)
        require(digest(path)==h and path.parent==X,'source changed')
        before=inspect.getsource(f);after=before
        for a,b in changes:
            require(after.count(a)==1,'ambiguous patch')
            after=after.replace(a,b)
        namespace=dict(f.__globals__)
        exec(compile(after,str(ENTRY)+'@'+path.stem,'exec'),namespace)
        functions.append(namespace[f.__name__])
        edits[path.name]=dict(sha256=h,before=sha(before.encode()),after=sha(after.encode()),changes=[list(x)for x in changes])
    require(digest(Path(flow.__file__))=='1320296e8cf73343bc5615d46bbdd7551a063a91c3a672fe7999fd1850117e17','access module')
    return edits,functions
def signed():
    cert=read(ROOT/'verified.json');approval=read(accept.AUTH)
    require(approval['teacher']==digest(ROOT/'verified.json') and approval['proof']==digest(accept.CHECK)and
        approval['code']==digest(accept.ENTRY) and approval['material']==cert['result'],'authority')
    accept.release(read(accept.CHECK),cert,digest(ROOT/'registration.json'))
    require(all((b/'STOP').is_file()and not(b/'verified.json').exists()for b in (X/'side',X/'native-direct')),'lost refusal')
    return cert
def targets():
    path=name(flow.svc.SIDE/'eligibility.json')
    require(flow.ALLOWED[path]=={'side','native-direct'},'unexpected permission')
    allow=dict(flow.ALLOWED);allow[path]={ROOT.name}
    return path,allow
def link(register=False):
    a=signed();patches,items=build()
    key,access=targets()
    with patch.multiple(flow,ALLOWED=access,OUT=ACCESS,HERE=ENTRY):
        control=flow.tests()
        errors={}
        for arm in 'AB':
            for worker in ('native-direct','side','native-rotation2','native-rotation/A','native-rotation/../side'):
                try:flow.checked(worker,key,arm,{})
                except ValueError as ex:errors[worker+'/'+arm]=str(ex)
                else:raise ValueError('ambiguous owner')
    binding=dict(code=digest(ENTRY),policy=digest(accept.AUTH),teacher=digest(ROOT/'verified.json'),corpus=a['result'],
        active=name(ROOT),patches=patches,negative=errors,access=control,
        inputs={name(f):digest(f)for f in (Path(cutlist112.__file__),Path(flow.__file__),accept.ENTRY,accept.lab.ENTRY,accept.CHECK)},
        explanation='Reader body and output schema retained except explicit function changes. Use this manifest with the S38 draw and attribution hashes.')
    if register:print(name(LOC),save(LOC,binding))
    require(read(LOC)==binding,'resolver')
    return items
def reference(which,files):
    outputs={name(q):digest(q)for q in files}
    rec=dict(locator=digest(LOC),student=digest(ST/'verified.json'),root=digest(ST/'registration.json'),artifacts=outputs)
    print(which,save(BASE/(which+'.json'),rec))
def run(mode):
    learner.st.torch.set_num_threads(1)
    if mode=='check':
        print([i.__name__ for  i in build()[1]])
        return
    if mode=='bind':link(True);return
    f,g,u=link()
    if mode=='teacher':
        with patch.multiple(flow,ALLOWED=targets()[1],OUT=ACCESS,HERE=ENTRY):flow.run(ROOT.name)
        p=ACCESS/ROOT.name/'verified.json';q=ACCESS/'registrations'/ROOT.name/'verified.json'
        require(read(p)['binding']==digest(q),'input references')
        print(name(BASE),save(BASE/'teacher.json',dict(branch=ROOT.name,locator=digest(LOC),
             graph=digest(q),observed=digest(p),authority=digest(accept.AUTH))))
        return
    contract=read(ST/'registration.json')['spec']
    require(contract['side']==read(LOC)['corpus']and contract['turn_diagnostic']['approval']==digest(accept.AUTH)and
        read(ST/'verified.json')['registration']==digest(ST/'registration.json'),'student')
    if mode=='sample':
        with patch.object(learner,'sampler',f):learner.check('S38')
        reference('sample',[learner.OUT/'S38.json',learner.OUT/'S38-addresses.json'])
    elif mode=='attribute':
        g(True)
        p=origin.BASE/'live';affect=read(p/'issued.json')
        materials=accept.review.BASE/'sources.json'
        require(digest(materials)==read(accept.CHECK)['proof'],'bank')
        labels=read(materials);stats=collections.defaultdict(collections.Counter)
        require(labels.keys()==affect.keys(),'complete')
        for k,r in affect.items():
            a=labels[k];tag=a['author'];positive=a['positive']
            require(r['decision']==a['id'] and r['step']==a['step'] and ('positive'in r['labels'])==positive,'case')
            if tag=='rotation':require('rotation-first-only'in r['labels'],'alternate')
            if tag=='direct':require('native-first-only'in r['labels'],'direct')
            for j in ('all',tag,tag+':'+a['category']):
                stats[j].update(tasks=1,helpful=int(positive),protective=int(not positive),hits=r['hits'],
                  never=int(not r['hits']),good_issues=r['hits']*positive,protective_issues=r['hits']*(not positive))
        require((stats['all']['good_issues'],stats['all']['protective_issues'])==(32768,16384),'exposures')
        save(BASE/'issued.json',stats)
        reference('attribute',[p/'verified.json',p/'issued.json',materials,BASE/'issued.json'])
        print({m:dict(stats[m])for m in ('corridor','direct','rotation')})
    elif mode=='skip':
        u();reference('skip',[omitted.BASE/'verified.json'])
    elif mode in ('students/S38','late/M1'):
        with patch.multiple(flow,ALLOWED=targets()[1],OUT=ACCESS,HERE=ENTRY):flow.run(mode)
        reference(mode,[ACCESS/mode/'verified.json',ACCESS/'registrations'/mode/'verified.json'])
    else:raise ValueError(mode)
if __name__=='__main__':run(sys.argv[1])
