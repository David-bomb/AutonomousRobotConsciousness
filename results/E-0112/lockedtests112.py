"""M-59 synthetic lock tests, no simulation or dispatch."""
from scope112 import *
import cutlist112,lockedorders112 as tool
import confirmtests112 as mock,types
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/start-binding-tests'/digest(ENTRY)[:10]
def assembled(label):
    p=BASE/label;old=tool.old;g=tool.g;ct=tool.ct;ic=tool.ic
    data=p/'outputs';root=data/'input-8';k='8'
    stage=old.PLANS[k];targets=[name(root/x/g.owner.LATE)for x in stage]
    key='progressive112-run-8'
    with patch.object(mock,'BASE',BASE),mock.area(p),patch.object(tool,'BASE',p/'locks'),patch.object(old,'BASE',p/'control'),(
          patch.object(old,'core',types.SimpleNamespace(BASE=data,ENTRY=data/'source',j=old.core.j,
               work=types.SimpleNamespace(seal=mock.late),get=lambda n:data/('input-'+str(n))))),(
          patch.object(tool,'main_teacher',lambda:'teacher')),patch.object(ct,'expected',lambda mode:(key,set(targets))):
        require(stage==['RN49','E50','M1'],'test shape')
        anchor=data/'anchors/N49.json';first=dict(weights='initial',key='donor')
        ah=save(anchor,dict(point=first))
        main=data/'registration.json';mh=save(main,dict(schedule=stage))
        save(old.core.ENTRY,dict(synthetic=True))
        plan=dict(anchor='N49',case=8,remaining=stage)
        signed=dict(authority=mock.SYNTH,plans={k:dict(plan=plan,anchor=ah,targets=targets)},master=mh)
        with patch.object(tool,'REG',sha(pack(signed))):
            context=old.context(k,signed);stamp='2000-01-02T03:04:05.001000+00:00'
            req=tool.request(context,stamp);leaf,outer=tool.starts(k)
            save(outer,tool.opening(context,stamp))
            launch=save(leaf,req if label!='time-swapped'else dict(req,time=stamp+'0'))
            reg=save(root/'registration.json',dict(spec=dict(donor=first,master=mh,plan=plan),
                  source=tool.file_set([main,anchor,old.core.ENTRY])))
            output={};parent=first;claims={};who={}
            for t in stage:
                loc=root/t;marker=loc/g.owner.LATE;v=name(marker)
                w=sha(t.encode());next_point=dict(weights=w,key=t+'-key')
                budget=save(loc/'budgets.json',{})
                seal=save(loc/'freeze.json',dict(registration=reg,signature=next_point,weights=w,end={},tag=t,parent=parent,budgets=budget))
                save(loc/'freeze-proof.json',dict(digest=seal))
                msg=dict(seal=seal,weights=w)
                g.publish(marker,msg,context);claims[v]=g.owner.publish(marker,msg,context)
                who[v]=g.booking(marker)
                body=mock.f.sample.fake_capsule(None,loc,seal)
                payload=mock.late.bundle_bytes(body)
                cap=save(loc/'evaluation.bin',payload)
                mat,links,rows,frames=mock.late.unpack_dev(payload,seal)
                if label!='no-npz'or t!='M1':save(loc/'public.npz',mat)
                if label!='no-links'or t!='M1':save(loc/'links.json',links)
                score=dict(weights=w,tape=save(loc/'dev.json',rows),frames=frames,wins=100,steps=100,bumps=0)
                save(loc/'evaluation-proof.json',dict(seal=seal,capsule=cap,score=save(loc/'score.json',score)))
                output[t]=save(loc/'verified.json',dict(freeze=seal,budget=budget,comparison=save(loc/'pairs.json',{}),
                       receipt=dict(receipt=next_point,dev=score,end={})))
                parent=next_point
            save(root/'E50/hist/E50-0/contract.json',dict(parent='RN49-key',teacher='foreign'if label=='teacher'else'teacher',
                 registration=reg,branch='E50-0',stage='E50',budget=0))
            body=dict(registration=reg,source=ah,rows=output)
            if label!='no-proof':save(root/'verified.json',body)
            receipt=mock.launch(key,claims)
            if label!='no-claims':ic.confirm(k,[(context,[receipt],claims,who)])
            reference=dict(outcome=sha(pack(body))if label!='wrong-proof'else'bad',registration=tool.REG,
                    claims='missing' if label in ('no-claims','wrong-claims')else digest(ic.BASE/'8.json'),count=3)
            save(old.BASE/'8.json',dict(proof=reference,launch=launch,restores=[],teacher=[],masks=[]))
            def tree():return tool.file_set([f for f in p.rglob('*')if f.is_file()])
            intact=tree()
            if label=='valid':
                result=tool.compare(k,signed)
                require(intact==tree(),'comparison wrote files')
                save(tool.BASE/'8-result.json',result)
                intact=tree()
                tool.verify(k,signed)
                require(intact==tree(),'verification wrote files')
                return dict(points=result['actor_count'],paths=len(result['files']))
            def check(fn):
                reason=mock.reject(fn)
                require(tree()==intact,'repaired faulty inputs')
                return reason
            why=check(lambda:tool.compare(k,signed))
            save(tool.BASE/'8-result.json',dict(not_valid=True))
            intact=tree()
            second=check(lambda:tool.verify(k,signed))
            require(why==second,'different read-only checks')
            exp={'no-links':'links.json','no-npz':'public.npz','no-claims':'8.json','no-proof':'verified.json',
                 'wrong-proof':'wrong arm certificate','wrong-claims':'wrong arm certificate','time-swapped':'different launch',
                 'teacher':'changed east parent or teacher'}[label]
            require(exp in why[1],'unrelated failure '+str(why))
            return dict(refusal=why)
def run():
    require(not BASE.exists(),'already tested')
    stamp='2026-01-02T03:04:05.000000+00:00'
    ctx=dict(key='progressive112-run-6',guard=tool.REG,targets={'synthetic-a','synthetic-b'})
    record=tool.request(ctx,stamp);info=tool.opening(ctx,stamp)
    p=BASE/'original.json';tool.exclusive(p,record)
    tool.verify_start(ctx,info,p)
    bad={}
    def refusal(k,func):
        try:func()
        except (ValueError,FileExistsError)as ex:bad[k]=str(ex)[:90]
        else:raise ValueError('accepted '+k)
    for k,data in [('time',dict(record,time=stamp.replace('03:04','03:05'))),('target',dict(record,targets=['different'])),
                   ('guard',dict(record,guard='invalid'))]:
        dest=BASE/(k+'.json');tool.exclusive(dest,data)
        refusal(k,lambda:tool.verify_start(ctx,info,dest))
    refusal('again',lambda:tool.exclusive(p,record))
    refusal('key',lambda:tool.verify_start(ctx,dict(info,key='other'),p))
    for k in ('claim','proof'):
        path=BASE/('missing-'+k+'.json')
        refusal(k,lambda:tool.check_seal({name(path):'invalid'},[path]))
        require(not path.exists(),'unexpected repair')
    refusal('drift',lambda:tool.check_seal({name(p):'other'},[p]))
    require(tool.required(p)==info['expected']and len(bad)==8,'refusal count')
    proof={kind:assembled(kind)for kind in ('valid','no-links','no-npz','no-claims','no-proof','wrong-proof','wrong-claims','time-swapped','teacher')}
    print(name(BASE),save(BASE/'verified.json',dict(control=digest(tool.ENTRY),source=digest(ENTRY),plan=tool.plan(),refused=bad,original=digest(p),checks=proof)))
if __name__=='__main__':run()
