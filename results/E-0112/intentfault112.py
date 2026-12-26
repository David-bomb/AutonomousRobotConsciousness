"""H-35, M-50. Controlled failures with synthetic one-step rides, isolated from all registered actors."""
from scope112 import *
import cutlist112
import contextlib, types
from unittest.mock import patch
import checkclaim112 as sample, claim112 as lock, claimtrack112 as report
import once112 as early, sealedfreeze112 as late, replayrisk112 as toy
runner=report.runner
HERE=Path(__file__)
BASE=X/'checks/intent-fault'/digest(HERE)[:10]
DEPS=[HERE,lock.ENTRY,runner.ENTRY,report.ENTRY,early.ENTRY,late.HERE,toy.ENTRY,sample.ENTRY,
      Path(early.original.__file__),Path(cutlist112.__file__),X/'scope112.py']
def denied(fn):
    try:fn()
    except (ValueError,FileExistsError)as ex:return str(ex)
    raise AssertionError('accepted incomplete input')
@contextlib.contextmanager
def mock(mod,root):
    require(root.is_relative_to(X/'checks') and mod in (early,late),'artificial only')
    calls=[]
    def capture(*args):
        calls.append(100)
        return sample.fake_capsule(*args)
    with toy.toy()as seen,patch.object(late.f,'net_digest',lambda n:n.code),patch.object(late,'capture_dev',capture):
        net=toy.Net()
        def evaluate(d):
            require(d.parent==root,'isolated synthetic folder')
            if mod is late:
                sample.freeze(d)
                return late.durable_dev(net,d)
            return early.make(dict(caller='artificial'),root,True)(net,d)
        yield evaluate,lambda:seen['commands'] if mod is early else sum(calls)
def branch(module):
    return ('seedguard112',['measure','roots']) if module is early else ('progressive112',['run','6'])
def simulate(module,root,callback,installer=None):
    """Use the original transaction and final reporter. Only the job body and authorization are artificial."""
    drv,args=branch(module)
    stub=types.SimpleNamespace(__file__=str(X/(drv+'.py')),dispatch=callback,run=callback)
    def import_one(x):
        require(x in (drv,module.__name__),'no executable imports')
        return stub if x==drv else module
    with patch.multiple(runner,BASE=root/'attempts-root',validate=lambda:'synthetic-authority',
                        importlib=types.SimpleNamespace(import_module=import_one)),(
            installer() if installer else contextlib.nullcontext()):
        runner.invoke(drv,args)
def missing(mod,root):
    """One result on disk, then interruption before the command report, then idempotent restart."""
    a,b=root/'one',root/'two';marker=lock.MARKERS[mod.__name__]
    with mock(mod,root)as(evaluate,count):
        def cut(*_):
            evaluate(a)
            raise InterruptedError('before command-level report')
        try:simulate(mod,root,cut)
        except InterruptedError:pass
        else:raise AssertionError('missing cut')
        require(count()==100 and (a/marker).is_file() and (a/'score.json').is_file() and not (root/'attempts-root').exists(),'failure position')
        saved={name(x):digest(x)for x in a.iterdir()if x.is_file()}
        def resume(*_):
            evaluate(a)
            require(count()==100 and all(digest(D/k)==v for k,v in saved.items()),'restart changed first measurement')
            evaluate(b)
        simulate(mod,root,resume)
        require(count()==200,'wrong command count')
    spec={name(d/marker)for d in (a,b)}
    token='-'.join([branch(mod)[0],*branch(mod)[1]])
    attempts=list((root/'attempts-root/attempts').glob('*.json'))
    require(len(attempts)==1 and read(attempts[0])['claims']=={name(b/marker):digest(b/marker)},'attempts')
    def fake_publish(k,h):
        require(k in spec and digest(D/k)==h,'unknown synthetic file')
        return h
    with patch.multiple(runner,BASE=root/'attempts-root',validate=lambda:'synthetic-authority'),(
         patch.multiple(report,BASE=root/'reports',expected=lambda _:(token,spec),publication=fake_publish)):
        reason=denied(lambda:report.verify('artificial'))
    require('missing targets' in reason and name(a/marker)in reason,'wrong refusal')
    return dict(measured=2,commands=200,available=sorted(spec),reported=read(attempts[0])['claims'],refusal=reason,
                test_report=name(attempts[0]),sha256=digest(attempts[0]))
def proof_only(mod,root):
    a,b=root/'normal',root/'proof-only'
    marker='dev-published.json' if mod is early else 'evaluation-proof.json'
    with mock(mod,root)as(evaluate,count):
        with lock.install(mod,{})as _:
            first=evaluate(a)
            require(evaluate(a)==first and count()==100,'ordinary read')
        save(b/marker,(a/marker).read_bytes())
        claims={}
        with lock.install(mod,claims):
            if mod is early:
                reason=denied(lambda:evaluate(b))
                require(not claims and count()==100,'early scored')
            else:
                require(evaluate(b)==first and count()==200 and len(claims)==1,'missing late repeat')
                reason=None
        return dict(proof=digest(b/marker),commands_before=100,commands_after=count(),extra=count()-100,
                    first=first,claims=claims,refusal=reason)
def capsule(mod,root):
    d=root/'one';marker=lock.MARKERS[mod.__name__]
    name_payload='dev-capsule.json' if mod is early else 'evaluation.bin'
    with mock(mod,root)as(evaluate,count):
        with lock.install(mod,{}):
            original=mod.save
            def stop(p,x):
                h=original(p,x)
                if p.name==name_payload:raise InterruptedError('after full capsule')
                return h
            with patch.object(mod,'save',stop):
                try:evaluate(d)
                except InterruptedError:pass
                else:raise AssertionError('missing cut')
        require(count()==100 and (d/marker).is_file()and (d/name_payload).is_file()and not (d/'dev.json').exists(),'capsule cut')
        claims={}
        with lock.install(mod,claims):
            score=evaluate(d)
        require(not claims and count()==100,'duplicate or reissue')
        return dict(recovered=score,commands=count(),claims=claims)
def main():
    before={name(p):digest(p)for p in DEPS}
    require(not BASE.exists(),'use a separate generation')
    rows={}
    for mod in (early,late):
        root=BASE/mod.__name__
        rows[mod.__name__]=dict(report=missing(mod,root/'command'),proof=proof_only(mod,root/'residue'),
                                capsule=capsule(mod,root/'capsule'))
    require(before=={name(p):digest(p)for p in DEPS},'code drift')
    print(name(BASE),save(BASE/'verified.json',dict(sources=before,checks=rows,
         limit='Synthetic only. No observation of historical duplicate execution.')),{k:v['proof']['extra'] for k,v in rows.items()})
if __name__=='__main__':main()
