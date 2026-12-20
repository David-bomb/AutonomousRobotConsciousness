"""M-45. Invoke only registered extra contrasts. No change to a fitting procedure or data selection."""
from scope112 import *
import cutlist112
import claim112 as lock
import importlib,contextlib,types
from unittest.mock import patch
ENTRY=Path(__file__);BASE=X/'checks/exclusive-extra'/digest(ENTRY)[:10]
CHECK=X/'checks/concurrent-intent/3fac816620/verified.json'
MAIN=('tailcontrast112','seedguard112','liveorigin112','workmatched112','progressive112')
def prereq():
    t=read(CHECK)
    paths=[ENTRY,lock.ENTRY,CHECK,*[X/(k+'.py')for k in MAIN],X/'checks/dispersion-safety/5192d8ef34/registration.json',
           X/'checks/terminal-controls/83cb6da5d3/registration.json',X/'late/M1/durable.json']
    require(digest(CHECK)=='edb187b368a3ea8e1d12b3f24e3a85a5caf1aa5afe0932a51ab114f241f5eb2c','approval')
    require(all(digest(D/f)==h for f,h in t['files'].items()),'tested software')
    return dict(control=digest(CHECK),sources={name(p):digest(p) for p in paths},
                limits='First marker only. Same signed drivers, maps, updates, modes, seeds and thresholds; indifferent to outcomes.')
def validate():
    sig=BASE/'registration.json';require(read(sig)==prereq(),'registry')
    return digest(sig)
def worker_data(driver,cmd):
    prefix=[sys.executable,'-B','-u','-X','utf8',str(X/(driver+'.py'))]
    require(cmd[:6]==prefix and len(cmd)==9 and driver=='seedguard112'and cmd[6:8]==['one','roots'] and cmd[-1]in ('96101','96102'),'unregistered child')
    return [*cmd[:5],str(ENTRY),driver,*cmd[6:]]
def guarded_roots(module):
    def launch(cmd,**kw):
        return original.Popen(worker_data('seedguard112',cmd),**kw)
    original=module.subprocess
    with patch.object(module,'subprocess',types.SimpleNamespace(Popen=launch,STDOUT=original.STDOUT)):
        module.branch('roots')
def paired(module):
    with module.guards.install():
        module.register()
        module.guards.PAIR(ENTRY,module.RUN,['liveorigin112'])
        module.compare()
def allowed(which,args):
    v=tuple(args)
    return ((which=='tailcontrast112'and v==('train',))or
        (which=='seedguard112' and (v in (('measure','local'),('measure','roots'),('measure','cut'),('branch','roots'))or
                                  v in [('one','roots',str(n))for n in (96101,96102)]))or
        (which=='liveorigin112' and v in (('run',),('A',),('B',)))or
        (which=='workmatched112' and v in (('joint',),('return',),('self',)))or
        (which=='progressive112' and v in [('run',str(i))for i in range(1,9)]))
def invoke(which,args):
    require(allowed(which,args),'unregistered action')
    reg=validate()
    kernel=importlib.import_module(which)
    require(Path(kernel.__file__)==X/(which+'.py'),'foreign driver')
    module=importlib.import_module('once112' if which=='seedguard112' else 'sealedfreeze112')
    claims={};started=utc();key='-'.join([which,*args]);child=which in ('seedguard112','liveorigin112') and args[0]in ('one','A','B')
    with lock.install(module,claims):
        if which=='tailcontrast112':kernel.train()
        elif which=='seedguard112':
            if args[0]=='branch':guarded_roots(kernel)
            else:kernel.dispatch(args[0],args[1],int(args[-1])if args[0]=='one'else None)
        elif which=='liveorigin112':
            if args[0]=='run':paired(kernel)
            else:kernel.cli(args[0])
        elif which=='workmatched112':kernel.produce(args[0])
        elif which=='progressive112':kernel.run(int(args[1]))
    result=dict(authority=reg,key=key,claims=claims)
    require(all(digest(D/f)==h for f,h in claims.items()),'claim mismatch')
    if child:
        # Keep child evidence in its existing stdout log. No writes outside its assigned arm.
        print('INTENTS45',pack(result).decode('utf-8'),flush=True)
    else:
        require(reg==validate(),'driver change')
        h=save(BASE/'attempts'/(key+'-'+sha(started.encode())[:14]+'.json'),dict(result,started=started,completed=utc()))
        print('INTENTS45',key,len(claims),h,flush=True)
def register():
    spec=prereq()
    for k in ('96001','96101','96102','96103'):
        cmd=[sys.executable,'-B','-u','-X','utf8',str(X/'seedguard112.py'),'one','roots',k]
        try:new=worker_data('seedguard112',cmd)
        except ValueError:require(k in ('96001','96103'),'child refused')
        else:require(new[-4:]==['seedguard112','one','roots',k] and allowed(new[-4],new[-3:]),'child')
    require(not allowed('tailcontrast112',['verify']) and not allowed('progressive112',['run','9'])and
            not allowed('seedguard112',['one','roots','95002'])and not allowed('joint112',['run']),'unexpected mode')
    save(BASE/'registration.json',spec)
    print(name(BASE),validate(),flush=True)
if __name__=='__main__':
    driver,*args=sys.argv[1:]
    if driver=='register':register()
    else:invoke(driver,args)
