"""M-08. Direct winners versus joint minimum on the certified training population only."""
from unseen112 import *
import side112 as impl
def compare_choices():
    root=X/'checks/direction'/digest(Path(__file__))[:10]
    v=augroot('returning',True)
    base=v/'hist/result.json';result=read(base)
    require(digest(base)==read(v/'verified.json')['data'] and len(result['differences'])==1,'exposure')
    freq=read(impl.shelf()/'hist/result.json')
    spec=dict(scope='paired diagnostic only, S37. Only certified training shapes. No feedback into selection.',controls=digest(base))
    reg=pin(root,spec,[Path(__file__),Path(impl.__file__),F/'reverse_native_expansion.py',F/'reverse_unreached_exploration.py',
                       impl.shelf()/'hist/result.json',impl.shelf()/'eligibility.json',impl.shelf()/'registration.json',v/'registration.json',v/'verified.json'])
    prior,orig,reg0,spec0,ctx,pilot,_=impl.prepare_side('hist')
    require(orig==impl.shelf()/'hist' and prior==impl.shelf() and reg0==freq['registration'],'control')
    records={}
    for t,pair in result['differences'].items():
        result0=read(orig/'tasks'/(t+'.json'))
        require(ctx['pool'][t]['record']==pair['selected'] and result['best'][t]['record']==pair['selected'],'selection')
        require(pair['other']['steps']<pair['selected']['steps'],'shorter')
        records[t]=dict()
        for choice,route in pair.items():
            f=root/choice
            sim=course.CourseRide(ctx['rows'][t])
            for i,a in enumerate(route['commands'],1):require(sim.step(int(a))[1]==(i==route['steps']),'prefix')
            require(sim.record()==route and route['success'],'physical record')
            func=ctx['filesame']
            def original_input(p,h):
                require(p.name==t+'.json' and h==ctx['labels'][t],'greedy')
                return func(CONTROL/'second/hist/tasks'/p.name,h)
            ctx.update(root=f,pool={t:dict(record=route)},which='alternate',filesame=original_input)
            ctx['process'](t)
            ctx['filesame']=func
            data=read(f/'tasks'/(t+'.json'))
            if choice=='selected':require(data==result0,'baseline S38')
            records[t][choice]=dict(steps=route['steps'],reward=route['actual_return'],certified=not data.get('withheld',False),
                 geometry=data['narrow_geometry'],point=data.get('step'),selected=('file' in data),target=data.get('winner'),sha=sha(pack(data)))
        require(records[t]['selected']['selected']==any(z['task']==t for z in freq['parents']),'consumption')
    save(root/'verified.json',dict(registration=reg,changes=records))
    print(name(root),records)
if __name__=='__main__':compare_choices()
