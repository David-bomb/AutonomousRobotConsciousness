"""H-38. Exercise the original restoration path without a trainer, actor or action rollout."""
from scope112 import *
import cutlist112,pinnedpicks112 as pin
PRE=pin.verify()
import llproof112 as fix
from unittest.mock import patch
import copy
ENTRY=Path(__file__);BASE=fix.BASE/digest(ENTRY)[:10]
worker=fix.worker;bridge=fix.archive;stream=fix.runner
KEY=worker.KEY;TAG=worker.TAG
PROOF='0afc746395cdd764cb5d2bf7d5c18a16c5f5a7a03a23389f93b73cd19c5d0267'
REG='c91a7757b5eeeee2089b1abace79ed617090fedadf9d2c26404eb45bde853442'
DONE='ec60acc47b25e2633b6a4fafb91f85636f9e3a6882d331fb2e41b9417ddc1b41'
MATCH='3efbb7ff666e0559c33b35c084fcf9d1d90f5b66fe3b9894642e98f89a597d89'
SPEC='ba7282bb7de914ee36cbaecf34f7bae433af1e742b9fda5fe8f60e525eb6724f'
def source(side):
    root=fix.OLD;old=root/side;job=old/TAG
    require(digest(worker.ENTRY)==fix.LEGACY and digest(root/'registration.json')==REG and
            digest(root/'verified.json')==DONE==digest(old/'done.json') and
            digest(root/'matched.json')==MATCH and read(root/'matched.json')==dict(source=DONE,steps=PROOF)and
            digest(old/'proof.json')==PROOF and digest(job/'contract.json')==SPEC,'original fingerprints')
    t=read(job/'contract.json');review=read(root/'verified.json');report=review['outputs'][KEY]
    require(t['registration']==review['registration']==REG and report==read(old/'reports'/(KEY+'.json')),'original registration')
    point,state,tape,info=bridge.obtain(job,t);notes=read(old/'proof.json')
    require(bridge.receipt(point)==read(root/'sync'/side/(TAG+'.json'))and 'llds'not in info and
            report[0]['key']==point['semantic'] and len(report)==1,'original receipt')
    doc=fix.validate(t,state,tape,notes)
    require(doc['notes']==PROOF and doc['groups']==report[0]['groups']==330 and
            doc['steps']==review['commands']==262877 and doc['updates']==review['updates']==11230,'original counts')
    return (t,state,tape,info,notes),doc
def denied(action,why):
    try:action()
    except ValueError as ex:
        require(why in str(ex),'unrelated failure '+str(ex))
        return str(ex)
    raise RuntimeError('accepted '+why)
def forbidden(*args,**kw):raise RuntimeError('attempted training')
def prepare(root,record):
    # The mock first state is distinct from the committed terminal state. Only its identity is used.
    t,state,tape,extra,notes=record
    first=dict(fake='initial state');rows={'synthetic':'no map'}
    init=dict(config=t['config'],parent=t['parent'],options=t['options'],tasks=sha(pack(rows)),before=stream.fingerprint(first))
    reg=save(root/'registration.json',dict(spec=dict(initial=init),source={name(fix.ENTRY):digest(fix.ENTRY)}))
    identity=dict(t,registration=reg,before=init['before'],tasks=init['tasks'])
    return identity,rows,first
def worker_path(root,side,fixture,actions,legacy=False):
    t,rows,first=fixture;reg=t['registration']
    current=[first]
    placeholder=object();learner=object();queue=object()
    def work(base,label):
        require((base,label)==(root,side),'scope')
        # Construct the very same two closures as in llbranch112.work.
        def base_digest(weights):
            require(weights is placeholder,'only mock initial input')
            return t['options']['initial']
        with patch.object(worker.s,'initial_weights',base_digest):fit=worker.s.fitter(t['config'],placeholder)
        getter=worker.s.collector(learner,t['config'])
        key,raw,_=worker.s.block(root,side,KEY,t['config'],reg,t['parent'],learner,queue,{},rows,b'',
             options=t['options'],fit=fit,collect=getter,calibrate=forbidden)
        out=current[0]['counters'];require(len(raw)>0 and key!=t['parent'],'same data')
        listing=[dict(stage=TAG,key=key,commands=out['commands'],updates=out['updates'],groups=out['groups'])]
        save(root/side/'reports'/(KEY+'.json'),listing)
        save(root/side/'done.json',dict(registration=reg,outputs={KEY:listing},commands=out['commands'],updates=out['updates']))
    def wait(folder,arm,tag,entry):
        require((folder,arm,tag)==(root,side,TAG)and current[0]is first,'late verification')
        actions.append('sync')
        save(root/'sync'/side/(tag+'.json'),entry)
    def install(l,q,state):
        require(l is learner and q is queue and actions==['sync'],'late install')
        actions.append('apply')
        current[0]=state
        return state['history']
    with patch.object(worker.s,'work',work),patch.object(worker,'OLD_COLLECT',lambda *args:forbidden),(
          patch.multiple(stream,full=lambda *args:current[0],install=install,wait_peer=wait,sample_groups=forbidden)),(
          patch.object(worker.fixed,'train_group',forbidden)):
        if legacy:
            with patch.object(worker,'DEST',root):worker.work(side)
        else:return fix.work(root,side,reg,restore=True)
def compare(root,src):
    t,state,tape,old,notes=src
    fixture=prepare(root,src);ident=fixture[0];actions=[]
    folder=root/'A'/TAG
    meta,_,_,_=bridge.commit(folder,ident,state,tape,old)
    reason=denied(lambda:worker_path(root,'A',fixture,actions,True),'one LLDS call per group')
    require(actions==['sync','apply']and (root/'A/done.json').is_file()and
            not (root/'A/proof.json').exists(),'failure order')
    actions.clear()
    caught=denied(lambda:worker_path(root,'A',fixture,actions),'no committed LLDS evidence')
    require(not actions,'legacy replay changed recipient')
    result={'legacy':reason,'guarded':caught,'key':meta['semantic']}
    save(root/'A/proof.json',notes)
    actions.clear()
    result['existing']=denied(lambda:worker_path(root,'A',fixture,actions,True),'one LLDS call per group')
    require(actions==['sync','apply']and digest(root/'A/proof.json')==PROOF,'prior notes')
    return result
def tree(root):
    return {name(p):digest(p)for p in root.rglob('*')if p.is_file()}
def run():
    require(not BASE.exists(),'already exercised')
    proof={};copies={}
    for side in 'AB':
        copies[side],proof[side]=source(side)
    require(proof['A']==proof['B'],'original proof')
    t,state,tape,info,notes=copies['A']
    main=compare(BASE/'former',copies['A'])
    results={};failed={}
    for mode in ('after-commit','after-done','existing','incomplete','unrelated','conflict','before-commit','no-reservation',
                 'bad-order','wrong-adv','new-digest','short-list','wrong-last'):
        root=BASE/mode;fixture=prepare(root,copies['A'])
        ident=fixture[0];both=[]
        for side in ('AB'if mode=='after-commit'else'A'):
            dst=root/side;job=dst/TAG;actions=[]
            _,s,train,extra,events=copies[side]
            point,_,_,fresh=fix.committed(job,ident,s,train,extra,events)
            require(point['semantic']!=main['key']and point['extra']!=sha(pack(extra))and point['parts']==proof[side]['parts'],'generation scopes')
            output=dst/'proof.json';token=fix.token(job)
            only,=job.glob('gen-*')
            if mode=='existing':save(output,events)
            elif mode=='after-done':
                saved=[dict(stage=TAG,key=point['semantic'],commands=262877,updates=11230,groups=330)]
                save(dst/'reports'/(KEY+'.json'),saved)
                save(dst/'done.json',dict(registration=ident['registration'],outputs={KEY:saved},commands=262877,updates=11230))
            elif mode=='incomplete':save(output,events[:-1])
            elif mode=='unrelated':save(output,events[1:]+events[:1])
            elif mode=='conflict':save(output,dict(unverified=True))
            elif mode=='before-commit':(only/'COMMIT').rename(only/'retained-marker')
            elif mode=='no-reservation':token.rename(dst/'retained-token')
            elif mode in ('bad-order','wrong-adv','new-digest','short-list','wrong-last'):
                # Build a different, internally consistent storage receipt, leaving the reservation intact.
                only.rename(dst/'retained-valid')
                data=copy.deepcopy(fresh)
                records=data['llds']['body']
                if mode=='bad-order':records[1],records[2]=records[2],records[1]
                if mode=='wrong-adv':records[1]['adv']='0'*64
                if mode=='short-list':records.pop()
                if mode=='wrong-last':records[-1]['adam']='0'*64
                if mode=='new-digest':records[7]['gradient']='0'*64
                data['llds']['proof']['notes']=sha(pack(records))
                bridge.commit(job,ident,s,train,data)
            start=tree(root)
            if mode in ('after-commit','after-done','existing'):
                z=worker_path(root,side,fixture,actions)
                require(actions==['sync','apply']and z==PROOF==digest(output),'proof reconstruction')
                after=tree(root);require(all(after.get(p)==h for p,h in start.items()),'rewrote input')
                before=tree(root);actions.clear()
                require(worker_path(root,side,fixture,actions)==z and actions==['sync','apply']and tree(root)==before,'non-idempotent')
                both.append(dict(notes=z,receipt=bridge.receipt(point),done=digest(dst/'done.json')))
                continue
            why={'before-commit':'missing committed generation','no-reservation':'wrong proof reservation',
                 'short-list':'incomplete LLDS notes','bad-order':'group or cutoff','wrong-adv':'LLDS data or updates',
                 'new-digest':'wrong proof reservation','wrong-last':'terminal identity'}.get(mode,'conflicting proof')
            failed[mode]=denied(lambda:worker_path(root,side,fixture,actions),why)
            require(not actions and tree(root)==start,'application before refusal')
        if both:
            require(all(row==both[0]for row in both),'pair mismatch')
            results[mode]=both
    require(len(failed)==10 and len(results)==3 and pin.verify()==PRE,'coverage')
    for side in 'AB':require(proof[side]==source(side)[1],'original drift')
    return dict(control=main,old=proof,accepted=results,rejected=failed,script=digest(ENTRY),kernel=digest(fix.ENTRY),
      scope='Only real recorded LLDS final states, tapes, group notes and storage. Mock initial state, peer and assignment. No policy, training, gradients or launch on live pairs.')
if __name__=='__main__':
    data=run()
    print(name(BASE),save(BASE/'verified.json',data),len(data['rejected']))
