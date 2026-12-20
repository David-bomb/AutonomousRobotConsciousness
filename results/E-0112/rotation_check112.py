"""Historical-only verification. Publish the evidence in hist/ inside its read/write guard."""
import discover112 as d
from discover112 import *
def checked(second):
    root=acquire_root(second,True);base=root/'hist'
    signature(second,True)
    plan=dict(code=digest(Path(__file__)),original=digest(X/'discover112.py'),registration=digest(root/'registration.json'),
              restriction='historical. seal data.z and verified.json in hist/, using the original guard unchanged')
    save(base/'target.json',plan)
    def target(p,x):
        if p.parent==root and p.name in ('data.z','verified.json'):p=base/p.name
        return save(p,x)
    d.save=target
    do_acquire(second,'hist')
    report=read(base/'verified.json')
    require(digest(base/'data.z')==report['raw'],'rotations')
    save(base/'seal.json',dict(spec=digest(base/'target.json'),result=digest(base/'verified.json')))
if __name__=='__main__':
    require(sys.argv[1] in ('initial','later'),'step')
    checked(sys.argv[1]=='later')
