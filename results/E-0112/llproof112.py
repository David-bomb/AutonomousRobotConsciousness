"""H-38. Bind LLDS notes before COMMIT and restore them before stream.block applies state.
Registration and the LLDS code stay separate. No CLI, device setup or worker at import.
"""
from scope112 import *
import cutlist112
import contextlib,inspect,types
from unittest.mock import patch
import bridge112 as archive,stream112 as runner,llbranch112 as worker
ENTRY=Path(__file__)
LEGACY='aa0f0cd391c11ace3dfc6b9cbff282df564a8d1a84fe18923c69ff6aa706f068'
BASE=X/'checks/llds-committed'/digest(ENTRY)[:10]
OLD=worker.DEST
def validate(t,state,tape,notes):
    require(t['branch']==worker.TAG and t['width']==32 and t['config']['method']=='llds'and
            t['budget']==262144 and t['prefix']==sha(b'')and t['seed']==95002,'wrong LLDS contract')
    count=state['counters'];weights=t['options']['initial']
    rows=tape.splitlines()
    require(isinstance(notes,list)and notes and len(rows)==len(notes)==count['groups'],'incomplete LLDS notes')
    steps=updates=0
    for i,(line,proof)in enumerate(zip(rows,notes,strict=True),1):
        row=json.loads(line)
        require(steps<t['budget'] and row['accepted'] and not row['pending'] and
                row['group']==proof['group']==i and len(row['adv'])==len(row['rides'])==32,'group or cutoff')
        actual=sum(len(a['commands'])for a in row['rides'])
        steps+=actual
        increments=2*((actual+47)//48)
        updates+=increments
        require(steps==row['commands'] and increments==row['applied']==proof['updates']==len(row['norms'])and
            updates==row['updates'] and sha(pack(row['adv']))==proof['adv'],'LLDS data or updates')
        equal=proof['aligned']
        require(proof['issued']==weights and proof['first'][2]==row['norms'][0] and
            proof['later_nonzero']==sum(n>0 for n in row['norms'][1:]) and
            equal['n']==equal['zero']==min(actual,48) and equal['min']==equal['max']==0,'LLDS diagnostics')
        for field in ('issued','after','end','adam','gradient','rng'):
            require(re.fullmatch('[a-f0-9]{64}',proof[field]),'bad proof format')
        weights=proof['end']
    require(steps>=t['budget']and count['commands']==steps and count['updates']==updates and
        weights==archive.initial_weights(state['net'])and notes[-1]['adam']==archive.fingerprint(state['adam'])and
        notes[-1]['rng']==archive.fingerprint(state['rng']['random']),'terminal identity')
    return dict(notes=sha(pack(notes)),steps=steps,updates=updates,groups=len(notes),transitions=len(notes)-1,
                final=weights,tape=sha(tape),contract=sha(pack(t)),source=digest(ENTRY),learner=LEGACY,
                parts={k:archive.fingerprint(v) for k,v in state.items()})
def check_output(path,notes):
    if path.exists() or path.is_symlink():
        require(path.is_file()and path.resolve()==path and path.read_bytes()==pack(notes),'conflicting proof')
def token(folder):
    return folder.parent/'llds-proof-reservation.json'
def bound(folder,doc):
    target=token(folder)
    require(target.is_file()and target.resolve()==target and target.read_bytes()==pack(doc),'wrong proof reservation')
def committed(folder,t,state,tape,extra,notes):
    require('llds'not in extra and not any((p/'COMMIT').is_file()for p in folder.glob('gen-*')),'already committed')
    # This additional binding changes the new semantic key deliberately.
    body=json.loads(pack(notes))
    doc=validate(t,state,tape,body)
    require(not (folder.parent/'proof.json').exists(),'previous proof')
    folder.parent.mkdir(parents=True,exist_ok=True)
    require(folder.parent.resolve()==folder.parent and not folder.is_symlink(),'indirect generation')
    record=token(folder)
    with record.open('xb')as handle:
        raw=pack(doc)
        require(handle.write(raw)==len(raw),'short proof reservation')
        handle.flush();os.fsync(handle.fileno())
    bound(folder,doc)
    result=archive.commit(folder,t,state,tape,dict(extra,llds=dict(body=body,proof=doc)))
    require(confirmed(folder,t,result)==body,'LLDS journal round trip')
    return result
def confirmed(folder,t,result):
    require(result is not None,'missing committed generation')
    meta,state,tape,extra=result
    require('llds'in extra and sha(pack(extra))==meta['extra']and meta['identity']==t,'no committed LLDS evidence')
    info=extra['llds'];events=info['body']
    doc=validate(t,state,tape,events)
    require(info['proof']==doc and meta['parts']==doc['parts']and meta['weights']==doc['final'],'wrong LLDS digest')
    bound(folder,doc)
    check_output(folder.parent/'proof.json',events)
    return events
def closure(fn,*names):
    node=worker.work.__code__
    for key in names:
        node,=[x for x in node.co_consts if isinstance(x,types.CodeType)and x.co_name==key]
    require(fn.__code__ is node and fn.__globals__ is vars(worker),'wrong worker function')
    return inspect.getclosurevars(fn).nonlocals
def attach(original,root,side,restore):
    def instrument(folder,arm,title,cfg,registration,parent,learner,queue,hist,rows,tape,**kw):
        require((folder,arm,title)==(root,side,worker.KEY)and not tape,'wrong LLDS launch')
        a=closure(kw['fit'],'fitted','one');b=closure(kw['collect'],'collect','record')
        notes=a['notes'];capture=a['capture']
        require(type(notes)is list and not notes and type(capture)is dict and not capture and
                capture is b['capture']and learner is b['l'],'unrelated proof buffer')
        real=root/side/worker.TAG
        counts=[]
        def get(path,t,required=True):
            require(not counts and not required and path==real,'unexpected read')
            counts.append('read')
            out=archive.obtain(path,t,False)
            if restore:
                events=confirmed(path,t,out)
                require(not notes and not capture,'prior buffer contents')
                notes.extend(events)
            else:
                require(out is None and not token(path).exists() and not (path.parent/'proof.json').exists()and
                    not any(path.glob('gen-*')),'previous LLDS generation')
            return out
        def put(path,t,state,train,extra):
            require(not restore and counts==['read'] and path==real and not capture,'unexpected write')
            counts.append('write')
            return committed(path,t,state,train,extra,notes)
        require(runner.obtain is archive.obtain and runner.commit is archive.commit,'foreign block API')
        with patch.multiple(runner,obtain=get,commit=put):
            answer=original(folder,arm,title,cfg,registration,parent,learner,queue,hist,rows,tape,**kw)
        require(not capture and counts==(['read']if restore else['read','write']),'missing LLDS boundary')
        return answer
    return instrument
def work(root,side,registration,*,restore):
    require(type(restore)is bool and side in ('A','B') and root.is_relative_to(BASE)and root.resolve()==root and
        permitted(root) and root!=OLD and digest(worker.ENTRY)==LEGACY and worker.OLD_BLOCK is runner.block,'wrong controller')
    require(digest(root/'registration.json')==registration and read(root/'registration.json')['source'][name(ENTRY)]==digest(ENTRY),'registration')
    root_side=root/side
    require(root_side.resolve()==root_side and (root_side/worker.TAG).resolve()==root_side/worker.TAG,'indirect side')
    with patch.multiple(worker,DEST=root,OLD_BLOCK=attach(runner.block,root,side,restore)):
        worker.work(side)
    proof=root_side/'proof.json'
    require(digest(proof)==read(token(root_side/worker.TAG))['notes'],'publication')
    return digest(proof)
