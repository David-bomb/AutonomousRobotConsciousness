"""L-07. Trap an implicit call in an isolated import. Static scan deliberately limited to named actions."""
from scope112 import *
import cutlist112,runpy,ast
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/import-dispatch'/digest(ENTRY)[:10]
OLD='cba3f8746e1b65f0e0203515d0edf4c8ba6dd81f2df5f541efef8bb6c6ae1126'
ORIGIN=X/'checks/retained-source'/OLD/'directchecks112.py'
CALLS=set('write_text write_bytes save run commit setup cpu_only submit Popen action_dev replay print cuda setup_late paired_register publish main write mkdir load_state_dict manual_seed'.split())
def visible(f):
    facts=[]
    for n in ast.parse(f.read_text('utf-8-sig')).body:
        if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.Import,ast.ImportFrom)) or isinstance(n,ast.If)and '__name__'in ast.unparse(n.test):continue
        for t in ast.walk(n):
            if isinstance(t,ast.Call):
                h=ast.unparse(t.func)
                if h.rsplit('.',1)[-1]in CALLS:facts.append((h,t.lineno))
    return facts
def run():
    import directmiddle112 as control
    script=X/'directchecks112.py';ctl=control.BASE/'checks/selftest.json'
    require(digest(ORIGIN)==OLD and visible(ORIGIN)[0]==('src.cpu_only',6),'origin')
    mark=digest(ctl)
    class Trap(Exception):pass
    def trap():raise Trap()
    with patch.object(control.src,'cpu_only',trap):
        try:runpy.run_path(str(ORIGIN),run_name='directchecks112')
        except Trap:pass
        else:raise ValueError('missing reproduction')
        ok=runpy.run_path(str(script),run_name='directchecks112')
        require(callable(ok['run'])and digest(ctl)==mark,'import')
    ledger={p.stem:digest(p)for p in X.glob('*112.py')}
    failures={q:t for q in sorted(ledger)if(t:=visible(X/(q+'.py')))}
    require(not failures,str(failures))
    m=sha(pack(ledger))[:12]
    print(name(BASE),m,save(BASE/(m+'.json'),dict(previous=OLD,current=digest(script),evidence=mark,
       old=visible(ORIGIN),new=visible(script),sources=ledger,actions=sorted(CALLS),count=len(ledger),scope='Only listed calls outside main, function and class bodies. Controlled trap at cpu_only on old and repaired entry.')))
if __name__=='__main__':run()
