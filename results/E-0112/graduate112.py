"""M-23. Preserve the signed apprentice algorithm. Verify and normalize its terminal receipt.
Write each student under its registered label. The original, unconditional consumer limits apply.
"""
from scope112 import *
import apprentice112 as student, guide112 as guide, safeexec112 as guards
import readproof112 as inspector, lineage112 as lineage
from unittest.mock import patch
import ast,tempfile
ENTRY=Path(__file__)
ROOT=X/'checks/graduation'/digest(ENTRY)[:10]
CODE=[ENTRY,Path(student.__file__),Path(guide.__file__),Path(lineage.__file__),Path(inspector.__file__),
      X/'access112.py',X/'dependencies.json',*guards.inputs(),guards.proof(guards.TEST)]
USES=student.USES
BOUNDS={k:[i for i in v if i<=USES[k]]for k,v in student.BUDGETS.items()}
STAGES=(*BOUNDS,*student.PREP)
def wire(entry,registration,label):
    require(set(entry)=={'key','protocol','outcomes'} and entry['protocol']==registration and
      entry['key']==label and label in STAGES and entry['outcomes'],'original receipt contract')
    return dict(key=label,registration=registration,outcomes=entry['outcomes'])
def old(label,h):
    tree=ast.parse(Path(student.__file__).read_text('utf-8-sig'))
    body,=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='teach']
    end=body.body[-1].value
    require(isinstance(end,ast.Call)and end.func.id=='save'and len(end.args)==2,'publisher changed')
    return eval(compile(ast.Expression(end.args[-1]),str(student.__file__),'eval'),
        {'__builtins__':{},'dict':dict},dict(reg=h,key=label,results={'S37-128':{'key':'test'}}))
def control():
    student.cpu_only()
    h=student.pin(ROOT,dict(probe='isolated end of actual student.teach, wire to real lineage verifier',stages=STAGES,
            used=USES,sites=BOUNDS,skip='S37 warm-up only through 128, archive controls retain other points'),CODE)
    for k in ('H29','S37','S38'):
        require(USES[k]==read(X/'dependencies.json')['main'][k]['budget']==BOUNDS[k][-1],'consumption')
    require(BOUNDS['S37']==[128]and all(v==student.BUDGETS[k]for k,v in BOUNDS.items()if k!='S37'),'control boundaries')
    cases={};label='S37'
    with tempfile.TemporaryDirectory(dir=ROOT)as tmp,patch.object(lineage,'X',Path(tmp)):
        save(Path(tmp)/'early/registration.json',dict(data={}))
        for mode in ('original','fixed','wrong-pair','wrong-both','mixed-names','wrong-label','wrong-budget','incomplete','forged'):
            place=Path(tmp)/mode
            reg=save(place/'registration.json',dict(subject=label,expected=128))
            receipt=old(label,reg)
            if mode=='mixed-names':receipt['registration']='unknown'
            if mode=='wrong-label':receipt['key']='S38'
            if mode=='wrong-both':receipt['protocol']='0'*64
            if mode=='incomplete':receipt['outcomes']={}
            if mode=='wrong-budget':receipt['outcomes']={'S37-512':{'key':'test'}}
            try:
                payload=receipt if mode=='original'else checked(receipt,reg,label,BOUNDS[label])
                if mode=='forged':payload['registration']='0'*64
                for arm in 'AB':
                    out=payload if mode!='wrong-pair' or arm=='A' else dict(payload,registration='0'*64)
                    save(place/arm/'done.json',out);save(place/arm/'read-set.json',[])
                save(place/'verified.json',payload)
                rec=lineage.inspect(mode,False)
            except (KeyError,ValueError) as err:
                require(mode!='fixed','fixed refusal')
                if mode=='original':require(isinstance(err,KeyError)and err.args==('registration',),'unrelated fail')
                cases[mode]=dict(rejected=True,cause=str(err))
            else:
                require(mode=='fixed'and rec['registration']==reg,'invalid receipt admitted')
                cases[mode]=dict(rejected=False,confirmed=reg)
    save(ROOT/'verified.json',dict(registration=h,probes=cases))
    print(name(ROOT),cases,flush=True)
def checked(entry,reg,label,sites):
    payload=wire(entry,reg,label)
    tags=([student.tag(student.ONLINE_KEYS[label],s['budget'])for s in sites] if label in student.PREP else
          [student.tagfit(label,t)for t in sites])
    require(sorted(payload['outcomes'])==sorted(tags),'extra or missing label budget')
    return payload
def run(label,mode,use_direct):
    require(label in STAGES and (not use_direct or label=='S38'),'unknown student')
    signed=ROOT/'verified.json';require(read(signed)['registration']==digest(ROOT/'registration.json'),'trial')
    for f,h in read(ROOT/'registration.json')['source'].items():require(digest(D/f)==h,'changed code '+f)
    flags=guide.GCODE if use_direct else []
    side=guide.SAFE_SIDE if use_direct else student.SIDESET
    work=student.LEARN/label
    extra=student.STUDENT_CODE+CODE+[signed]+flags
    with guards.install(),patch.multiple(student,BUDGETS=BOUNDS,STUDENT_CODE=extra,SIDESET=side):
        if mode=='run':
            if label=='S38':
                if use_direct:guide.refused()
                approved=read(side/'verified.json')
                require(approved['registration']==digest(side/'registration.json')and approved['gate'],'unconfirmed side input')
            student.register_student(label)
            args=[label]+(['direct']if use_direct else [])
            guards.PAIR(ENTRY,work,args)
            check=read(work/'verified.json');sig=digest(work/'registration.json')
            require(check['key']==label and check['registration']==sig,'publication')
            carried=student.pair_input(student.own_graduate(label))
            receipt=check['outcomes'][student.own_graduate(label)[1]]
            require(receipt.get('semantic',receipt.get('key'))==carried['key'],'chosen threshold')
            save(ROOT/(label+'.json'),dict(registration=sig,terminal=digest(work/'verified.json'),consumer=carried,
                selected=student.own_graduate(label)[1],published=list(check['outcomes']),direct=use_direct))
            return
        require(mode in ('A','B'),'worker')
        file=work/'registration.json'
        reg=digest(file);sites=read(file)['spec']['sites']
        require(read(file)['source'][name(ENTRY)]==digest(ENTRY),'wrapper not bound')
        require(name(Path(guide.__file__)) in read(file)['source'],'code')
        if label=='S38':require(read(file)['spec']['side']==read(side/'verified.json')['result'],'chosen side bank')
        def checked_save(p,v):
            if p==work/mode/'done.json':v=checked(v,reg,label,sites)
            return save(p,v)
        with patch.object(student,'save',checked_save):student.teach(label,mode)
if __name__=='__main__':
    if sys.argv[1]=='check':control()
    else:
        for label in sys.argv[1].split(','):run(label,sys.argv[-1],'direct' in sys.argv[2:])
