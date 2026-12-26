"""Dev replay at registered points only and independent transfer schedules for students."""
from scope112 import *
import clockproof112 as clock,devproof112 as dev
from unittest.mock import patch
HERE=Path(__file__);OUT=X/'checks/teacher-consumers'/digest(HERE)[:10]
TARGETS={'H29':2048,'S37':128,'H33':4096,'prior':512,'chosen':128,'prior-online':4096,'chosen-online':4096,'S38':2048}
ONLINE={'H33':'hard','prior-online':'prior','chosen-online':'chosen'}
def read_program(spec):
    k=spec['key'];v=spec['sites']
    require(k in ONLINE and spec['name']=='grpo-g4-suffix-policy-'+ONLINE[k]+'-s95002-elite-transfer','student label')
    require([c['budget']for c in v]==[4096,16384,65536,131072] and all(c['method']=='grpo'for c in v),'bounds')
    return {spec['name']:v}
def registration(k):
    folder='providers/goal-count-all-extra' if k=='X32'else 'students/'+k
    root=X/folder;s=read(root/'registration.json')['spec'];done=read(root/'verified.json')
    require(done['registration']==digest(root/'registration.json'),'signed student')
    if k=='X32':
        require(s['stage']=='goal-count-all-extra'and len(s['program'])==1 and s['dev']==[65536],'X32')
        name_=next(iter(s['program']))
        require(name_=='grpo-g4-goal-count-all-extra-s95002-elite-transfer','consumer')
        seen=done['outputs'][name_]
    else:
        require(k in TARGETS and s['key']==k and done['key']==k and s['dev']==[TARGETS[k]],'student')
        name_=next(iter(read_program(s)))if k in ONLINE else k
        seen=done['outcomes']
    tag=name_+'-'+str(s['dev'][0])
    for arm in 'AB':
        actual=[p.name for p in (root/'sync'/arm).glob('*-dev.json')]
        require(actual==[tag+'-dev.json'] and read(root/'sync'/arm/actual[0])==seen[tag]['dev'],'declared scores only')
    return folder,tag,seen[tag]['dev']
def audit(argv):
    arena=dev.panel()
    for k in argv:
        folder,tag,want=registration(k)
        record=dev.one(folder,tag,arena)
        require(want==record['report'],'report')
        out=dict(source=digest(X/folder/'verified.json'),tag=tag,panel=digest(dev.OUT/'panel.json'),script=digest(HERE),validator=digest(dev.HERE),data=record)
        if k in ONLINE:
            with patch.object(clock,'programs',read_program):clock.run([folder])
            out.update(clock=digest(clock.BASE/folder/'verified.json'))
        save(OUT/(k+'.json'),out)
        print(name(OUT),k,record['score'],record['by_skill'],record['observed']['steps'],flush=True)
if __name__=='__main__':audit(sys.argv[1:])
