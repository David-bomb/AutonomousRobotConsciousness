"""Reproduce the two restart windows after M1 on existing local copies only. Never score or train."""
import cutlist112
import freeze112 as f, stream112 as s, end112 as end
from scope112 import *
from unittest.mock import patch
from types import SimpleNamespace
HERE=Path(__file__)
TEST=X/'checks/freeze-gap'/digest(HERE)[:10]
LOCAL=X/'local/M1-pre'
BASE=next(LOCAL.glob('gen-*'))
def original():
    ident=read(BASE/'receipt.json')['identity']
    res=f.load(LOCAL,ident)
    require(res[0]['weights']==read(LOCAL/'closure.json')['summary']['weights'],'archival match')
    return res
def cached(res,folder):
    m,st,tape,info=res
    stats={'obtained':0,'installed':0,'trained':0}
    def used(*a):
        stats['obtained']+=1
        return res
    def saved(*a):
        stats['installed']+=1
        return {}
    def forbidden(*a,**kw):
        stats['trained']+=1
        raise AssertionError('must never retrain cached branch')
    cfg=dict(budget=1024,group=4,seed=95002)
    with patch.multiple(s,full=lambda *a:st,obtain=used,install=saved,sample_groups=forbidden,wait_peer=lambda *a:None):
        y=s.block(folder,'A','M1',cfg,'fixture','original',None,None,{},[],b'')
    require(y[:2]==(m['semantic'],tape) and stats==dict(obtained=1,installed=1,trained=0),'cache path')
    return stats
def probe():
    reg=f.pin(TEST,dict(scope='offline M1-pre and control, cached block, no GPU or dev navigation'),
          [HERE,Path(f.__file__),Path(end.__file__),Path(s.__file__),*sorted(BASE.iterdir()),LOCAL/'closure.json'])
    res=original();m,st,tape,info=res
    for a in 'AB':save(TEST/'sync'/a/'M1-1024.json',f.receipt(m))
    calls=cached(res,TEST)
    caught={}
    def restored(*a,**kw):return res,{}
    def flow(k,arm):
        data,summary=end.prepared_online()
        caught['ram']=len(summary['monitor'])
        end.local_assess(TEST,arm,k,data,reg,summary,set())
    with patch.multiple(f,CERT=TEST,prepared_online=restored,wait_peer=lambda *a:None,net_digest=lambda *a:m['weights']),patch.object(f.act,'cuda_policy',lambda z:z),patch.object(end,'run_end',flow):
        try:f.worker('A')
        except ValueError as ex:require(str(ex)=='steps','unexpected');caught['error']=str(ex)
        else:raise AssertionError('old step loss did not reproduce')
        save(TEST/'A/dev.json',read(LOCAL/'dev.json'))
        with patch.object(f,'detail',side_effect=AssertionError('second score')):
            try:f.one_dev(None,TEST/'A')
            except ValueError as ex:require(str(ex)=='do not rerun M1','unexpected');caught['existing_dev']=str(ex)
            else:raise AssertionError('existing dev unexpectedly accepted')
    require(caught['ram']==0 and len(info['adam_steps'])==m['end']['updates']==36,'step count')
    report=dict(registration=reg,archive=m['semantic'],expected=m['end']['updates'],resume=calls,failures=caught,
             boundaries='post-COMMIT with restored state, post-dev.json before final proof; no historical restart inferred')
    save(TEST/'verified.json',report);print(name(TEST),report)
if __name__=='__main__':probe()
