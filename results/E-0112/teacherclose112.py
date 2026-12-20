"""H-27. Only permit the opposite complete receipt of the current pair.
Recover the sealed output of the first pair and always register the fixed reader for the second.
"""
import scope112
from paired112 import *
import paired112 as origin,engine112 as engine
from unittest.mock import patch
ENTRY=Path(__file__)
WORK=X/'checks/teacher-exchange'/digest(ENTRY)[:10]
CODE=[ENTRY,Path(origin.__file__),Path(engine.__file__),X/'bridge112.py',X/'early112.py']
def opposite(root,arm):
    require(root in (PAIRS/'first',PAIRS/'second') and arm in ('A','B'),'arm')
    return root/'sync'/('A'if arm=='B'else'B')/'complete.json'
def permit(root,arm,files):
    return own_input(root,arm,[*files,opposite(root,arm)])
def access_tests():
    probes={}
    for stage in ('first','second'):
        root=PAIRS/stage
        for arm in 'AB':
            other='A'if arm=='B'else'B'
            point=opposite(root,arm)
            # Exercise the production predicate on path values, without opening sibling data.
            for new in (False,True):
                capture=[]
                with patch.object(engine.sys,'addaudithook',capture.append):
                    opened=(permit if new else own_input)(root,arm,[])
                guard,=capture
                paths=[point,point.with_name('weights.pt'),root/other/'done.json',root/other/'result.json',
                       root/other/'tasks'/'row.json',root/other/'tasks'/'row.npz',root/other/'state.pt',
                       opposite(PAIRS/('first' if stage=='second'else'second'),arm),root/'registration.json']
                allowed=[]
                for p in paths:
                    try:guard('open',(str(p),'rb',0))
                    except PermissionError:pass
                    else:allowed.append(name(p))
                require(allowed==([name(point)]if new else[])+[name(root/'registration.json')]and set(allowed)==opened,'access rules')
                probes['/'.join((stage,arm,'corrected'if new else'former'))]=dict(allowed=allowed,rejected=len(paths)-len(allowed))
    return probes
def consistent(summary,receipt,registration,result,n):
    require(receipt==summary and summary['registration']==registration and summary['result']==result and
            n==960 and summary['issues']==0,'invalid prior publication')
def inspect(root,blocked):
    reg=read(root/'registration.json');stamp=digest(root/'registration.json')
    require(not reg['spec']['control'] and reg['spec']['stage']==root.name,'stage')
    for f,h in reg['source'].items():require(digest(D/f)==h,f)
    require(reg['spec']['parents']=={k:pair_input(v)for k,v in zip(('old','new'),teacher_origins(root.name,False),strict=True)},'origins')
    notes={};controls={};output=[]
    for arm in 'AB':
        home=root/arm;summary=read(home/'done.json');r=home/'result.json'
        ids=[t['task_id']for t in bundle(LAYOUT,arm)[0]['family']['native']]
        rows=read(r);check=read(root/'sync'/arm/'complete.json')
        require(rows['order']==ids and set(ids)==set(rows['files']) and rows['plan']==stamp and not rows['fail'],'coverage')
        require(rows['stats']==summary['stats'] and rows['counts']==summary['counts'],'totals')
        consistent(summary,check,stamp,digest(r),len(ids))
        hits=0
        for bad in [({},check,stamp,digest(r),960),(summary,{},stamp,digest(r),960),
                    (summary,check,'z',digest(r),960),(summary,check,stamp,'f',960),
                    (summary,check,stamp,digest(r),959),(dict(summary,issues=1),dict(summary,issues=1),stamp,digest(r),960)]:
            try:consistent(*bad)
            except (KeyError,ValueError):hits+=1
        require(hits==6,'rejection')
        files={}
        for t in ids:
            f=home/'tasks'/(t+'.json')
            require(f.parent==home/'tasks' and digest(f)==rows['files'][t],'task proof')
            item=read(f);h=digest(f.with_suffix('.npz'))
            require(item['tid']==t and item['sha']==h,'arrays')
            files[t]=[rows['files'][t],h]
        controls[arm]=dict(coverage=len(files),digest=sha(pack(files)),result=digest(r),
                           ready=digest(home/'done.json'),receipt=digest(root/'sync'/arm/'complete.json'))
        output.append(summary)
        if blocked:
            log,=list(root.glob(arm+'-*.log'))
            require(('PermissionError: unregistered input '+name(opposite(root,arm)))in log.read_text('utf-8-sig'),'different incident')
            notes[arm]=dict(error_log=digest(log),reads=digest(home/'reads-0.json'))
    require(controls['A']==controls['B'] and output[0]==output[1],'disagreement')
    if blocked:
        require(digest(root/'STOP') and read(root/'STOP')['returncode']!=0 and not (root/'verified.json').exists(),'failed first only')
    return dict(coverage=controls,incidents=notes,original=stamp,report=output[0],probes=access_tests(),denied=12)
def prepare():
    cpu_only();root=PAIRS/'first'
    report=inspect(root,True)
    stamp=pin(WORK,dict(original=report['original'],stage='first',action='reopen and compare, no sampling or re-training',ready=report['report']),
        [*CODE,root/'STOP',root/'registration.json',*[p for arm in 'AB' for p in
          (root/arm/'result.json',root/arm/'done.json',root/arm/'reads-0.json',opposite(root,arm))]])
    save(WORK/'before.json',dict(registration=stamp,**report))
    print(name(WORK),'untouched',report['coverage']['A'],flush=True)
def recovery(arm):
    cpu_only();stage='first';base=PAIRS/stage
    proof=read(WORK/'before.json');registration=read(WORK/'registration.json')
    require(proof['registration']==digest(WORK/'registration.json') and all(digest(D/p)==v for p,v in registration['source'].items()),'inputs')
    clean=proof['report']
    with patch.object(origin,'own_input',permit):
        root,rows,nets,opened=inputs_pair(stage,arm)
        require(root==base/arm and len(rows)==960 and clean==read(root/'done.json'),'prior result')
        prior=set(read(root/'reads-0.json'))
        def sealed(p,value):
            require(p in (root/'result.json',root/'done.json') and p.read_bytes()==pack(value),'different reconstructed bytes')
            return digest(p)
        with patch.object(origin,'save',sealed):
            accept(stage,arm)
        point=name(opposite(base,arm))
        # reads-0 is closed after sampling. accept() then re-hashes the already permitted registration.
        planned=prior|{point,name(base/'registration.json')}
        require(opened==planned and point not in prior,('access difference',sorted(opened^planned)))
        save(root/'reads-sync.json',sorted(opened))
        print(arm,'peer',point,'accepted',len(opened),flush=True)
def publish():
    cpu_only();base=PAIRS/'first'
    report=inspect(base,True);initial=read(WORK/'before.json')
    require(dict(registration=digest(WORK/'registration.json'),**report)==initial,'changed predecessor')
    for a in 'AB':
        require(set(read(base/a/'reads-sync.json'))==set(read(base/a/'reads-0.json'))|
                {name(opposite(base,a)),name(base/'registration.json')},'authorization')
    answer=dict(plan=digest(WORK/'registration.json'),pre=digest(WORK/'before.json'),outcome=sha(pack(report['report'])),
        outside=[digest(base/a/'reads-sync.json')for a in 'AB'],stop=digest(base/'STOP'))
    save(WORK/'verified.json',answer)
    require(save(base/'verified.json',report['report'])==answer['outcome'],'consensus')
    print(name(WORK),'recovery',answer['outcome'],flush=True)
def contract():
    base=PAIRS/'first';result=read(WORK/'verified.json')
    require(result['outcome']==digest(base/'verified.json') and result['stop']==digest(base/'STOP')and
            result['plan']==digest(WORK/'registration.json') and result['pre']==digest(WORK/'before.json'),'first agreement')
    return [*CODE,WORK/'verified.json',WORK/'registration.json',WORK/'before.json']
def second(arm):
    stage='second';root=PAIRS/stage
    required=contract()
    if arm=='run':
        with patch.object(origin,'P_CODE',P_CODE+required):
            teacher_reg(stage,False)
        run_pair(ENTRY,root,['second'])
        m=inspect(root,False)
        require(m['report']==read(root/'verified.json'),'terminal')
        save(WORK/'second.json',m)
    else:
        require(arm in ('A','B'),'second lane')
        reg=read(root/'registration.json');require(all(reg['source'][name(p)]==digest(p) for p in required),'fixed permission')
        reads=[]
        def record(home,who,files):
            opened=permit(home,who,files);reads.append(opened);return opened
        with patch.object(origin,'own_input',record):
            run_chunks(stage,arm,0,1);accept(stage,arm)
            accessed,=reads
            require(accessed==set(read(root/arm/'reads-0.json'))|
                    {name(opposite(root,arm)),name(root/'registration.json')},'extra sources')
            save(root/arm/'reads-sync.json',sorted(accessed))
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='prepare':prepare()
    elif mode=='recover':recovery(sys.argv[2])
    elif mode=='publish':publish()
    elif mode=='second':second(sys.argv[2])
    else:raise ValueError(mode)
