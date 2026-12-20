"""Two-process offline interruption controls, with a real 36-step local log and saved records only."""
import sealedfreeze112 as u,loststeps112 as old,bridge112
from scope112 import *
import zlib,copy
from unittest.mock import patch
f=u.f;s=u.s
OUT=u.TEST;PRE=f.VER/'control'
def fixture():
    m,st,raw,extra=old.original()
    log=copy.deepcopy(extra['adam_steps'])
    for row in log:
        row['gradient']=row.pop('grad');row['maximum']=row.pop('delta_max')
    rows=[json.loads(line)for line in raw.splitlines()];previous=0
    for row in rows:
        stop=row['updates'];norms=[r['norm']for r in log[previous:stop]]
        require(max(norms,default=0)==row['max_grad'],'saved gradient record')
        row.update(applied=stop-previous,norms=norms,adv=row.pop('advantage'));previous=stop
    t=dict(m['identity'],branch='M1-1024',codec='zlib',options=dict(parameter_mask=[623],parent=m['identity']['parent']))
    return t,st,bridge112.tape_text(rows),dict(source=m['semantic']),log
def regtest():
    paths=[u.HERE,u.PROBE,Path(u.cutlist112.__file__),old.HERE,Path(f.__file__),Path(s.__file__),Path(bridge112.__file__),
           Path(f.end112.__file__),Path(bridge112.storage.__file__),old.TEST/'verified.json',old.LOCAL/'dev.json',*sorted(old.BASE.iterdir()),
           PRE/'verified.json',PRE/'public.npz',PRE/'links.json']
    return f.pin(OUT,dict(scope='fixture at 1024. No CUDA execution or new episode. Real local archival state, optimizer steps and reference frames.',
                  conversion='rename trace fields, enrich groups with saved norms and applied count, as in stream112'),paths)
def archive_capture(net,teacher,d):
    require(net is None and teacher is None,'unwanted inference')
    z=read(PRE/'verified.json')['proof']
    x=f.read_probe(PRE/'public.npz',z['inputs'])
    require(f.save_np(d/'public.npz',x)==z['inputs'] and f.save(d/'links.json',read(PRE/'links.json'))==z['indexes'],'old frames')
    return read(old.LOCAL/'dev.json'),z
def begin():
    reg=regtest();t,st,raw,detail,log=fixture()
    for arm in 'AB':
        d=OUT/arm
        if arm=='B' and not (d/'M1-1024/contract.json').is_file():
            def fault(root,i,state,b,extra):return f.publish(root,i,state,b,extra,interrupt='receipt.json')
            with patch.object(bridge112,'publish',fault):
                try:u.commit_with(log,d/'M1-1024',t,st,raw,detail)
                except InterruptedError as ex:require(str(ex)=='receipt.json','fault')
                else:raise ValueError('fault ignored')
            require(u.load_with(d/'M1-1024',t,False) is None,'partial')
        item=u.load_with(d/'M1-1024',t,False)
        if item is None:
            with u.hooks():
                trace=[]
                f.record_steps(None,trace)
                trace.extend(log)
                item=s.commit(d/'M1-1024',t,st,raw,detail)
        sig=bridge112.receipt(item[0])
        save(OUT/'sync'/arm/'M1-1024.json',sig)
        seal=save(d/'freeze.json',dict(signature=sig,weights=sig['weights'],registration=reg,counters=item[0]['end']))
        save(d/'freeze-proof.json',dict(digest=seal))
        initial=save
        def fail(p,x):
            if arm=='B' and p.name=='score.json':raise InterruptedError('dev saved')
            return initial(p,x)
        with patch.object(f,'net_digest',return_value=sig['weights']),patch.object(f,'detail',archive_capture),patch.object(u,'save',fail):
            try:u.durable_dev(None,d)
            except InterruptedError as ex:require(arm=='B' and str(ex)=='dev saved','dev fault')
            else:require(arm=='A','dev fault ignored')
        require((d/'dev.json').is_file() and (arm=='A')==(d/'score.json').exists(),'windows')
    save(OUT/'before.json',dict(registration=reg,signature=sig,pid=os.getpid(),steps=len(log)))
    print(name(OUT),'ready',len(log))
def verify():
    reg=regtest();before=read(OUT/'before.json')
    require(before['registration']==reg and os.getpid()!=before['pid'],'clean reader')
    t,st,raw,detail,log=fixture()
    bad={};signs=[]
    def refuse(label,fn):
        try:fn()
        except (ValueError,TypeError,KeyError,OSError)as ex:bad[label]=str(ex)[:120]
        else:raise AssertionError(label+' accepted')
    for arm in 'AB':
        d=OUT/arm;cut=d/'M1-1024'
        require(len(list(cut.glob('gen-*')))==1+(arm=='B'),'incomplete generation retained')
        with u.hooks():res=s.obtain(cut,t)
        require(bridge112.receipt(res[0])==before['signature'] and res[2]==raw and f.fingerprint(res[1])==f.fingerprint(st),'state mismatch')
        with patch.object(u,'OLD_CHECK',lambda *a:a[5]['monitor']):
            for source in ([],log):require(u.checked(OUT,arm,'M1',res,reg,dict(monitor=source),set())==log,'journal not restored')
            refuse(arm+'-memory',lambda:u.checked(OUT,arm,'M1',res,reg,dict(monitor=log[:-1]),set()))
        refuse(arm+'-budget',lambda:u.load_with(cut,dict(t,budget=4096)))
        for field in ('step','before_m','norm','net','adam','gradient','delta','missing','hash','state','mask'):
            changed=copy.deepcopy(res)
            trace=changed[3]['optimizer_trace']
            if field=='missing':trace.pop()
            elif field=='hash':trace[0]['norm']=99
            elif field=='mask':changed[0]['identity']['options']['parameter_mask']=[622]
            elif field=='state':changed[1]['adam']={}
            else:trace[-1][field]='0'*64 if field in ('net','adam')else ('x' if field=='gradient'else -1)
            if field!='hash':changed[0]['extra']=sha(pack(changed[3]))
            refuse(arm+'-'+field,lambda:u.verify_trace(changed))
        with patch.object(f,'net_digest',return_value=res[0]['weights']),patch.object(f,'detail',side_effect=AssertionError('second score')):
            result=u.durable_dev(None,d)
            require(result['wins']==50 and result['frames']==read(PRE/'verified.json')['proof'],'reference')
            seal=digest(d/'freeze.json')
            body=(d/'evaluation.bin').read_bytes()
            refuse(arm+'-tampered',lambda:u.unpack_dev(body[:-1],seal))
            refuse(arm+'-foreign',lambda:u.unpack_dev(body,'0'*64))
            gap=d/'unsettled'
            for fn in ('freeze-proof.json','freeze.json','evaluation-start.json'):save(gap/fn,(d/fn).read_bytes())
            refuse(arm+'-in_progress',lambda:u.durable_dev(None,gap))
            signs.append(dict(steps=sha(pack(log)),score=digest(d/'score.json'),dev=digest(d/'evaluation-proof.json'),receipt=f.receipt(res[0])))
    require(len(bad)==32 and signs[0]==signs[1],'results')
    out=dict(registration=reg,source=digest(OUT/'before.json'),control=signs[0],rejections=bad,
             trace_steps=len(log),dev_reads_only=True,interrupted=['pre-COMMIT','post-COMMIT','after dev.json, before score.json'])
    save(OUT/'verified.json',out);print(name(OUT),out['trace_steps'],len(bad),signs[0]['score'])
if __name__=='__main__':{'begin':begin,'verify':verify}[sys.argv[1]]()
