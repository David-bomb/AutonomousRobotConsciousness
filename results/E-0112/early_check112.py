from early112 import *
import ast,difflib
def check_sarsa():
    s=lines(e(96)/'train.jsonl')
    f=[r for r in s if r['tier']==1][:16];z=[r for r in s if r['tier']==2]
    h=[]
    for i,(tag,n) in enumerate(zip(STAGES[:5],(16,16,32,80,80))):
        c=(f if not i else z)[:n];prior=f if i else []
        r=read(X/'dependencies.json')['teacher'][i];s=r['seed']
        item=course.trainer.training_plan(c,prior,'x',0,95002,s)
        require(item['rows_sha256']==r['sampler']['rows_sha256'],tag);h.append(item['rows_sha256'])
    for k in ('runtime.py','series.py'):
        p=e(95)/'historical'/k
        require(digest(p)==read(e(96)/'registration.json')['sources'][k],'historical')
    old=e(95)/'historical/runtime.py'
    module=dict(__name__='oldruntime')
    exec(compile(old.read_text('utf-8-sig'),str(old),'exec'),module)
    import runtime
    for row in f+z:
        left=module['Ride'](row);right=runtime.Ride(row)
        for act in (0,7,5,3,6,1,2,4):
            require(left.view()==right.view(),'input')
            x=left.step(act);y=right.step(act)
            require(x==y,'physics')
            if x[1]:break
        require(left.record()==right.record(),'record')
    return dict(block_rows=h,comparison=len(f)+len(z))
def check_locks():
    setup()
    # Read only frozen data, and exercise the real writer/guard on dummy states.
    dest=X/'checks'/uuid.uuid4().hex/'A'
    files=raw_inputs()
    log=fresh_only(dest,files)
    save(dest.parent/'sync/A/start.json',dict(example=0))
    require(len(teach())==1000 and len(course.bank('train'))==900,'train')
    try:read(e(102)/'scratch/b12/weights.pt')
    except PermissionError:pass
    else:raise ValueError('old policy access open')
    return sorted(log)
if __name__=='__main__':
    data=check_sarsa()
    print(data)
    print(check_locks())
