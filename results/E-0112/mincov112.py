"""H-19. Test the coverage logic without training. Hold out the tail of a known complete train stream."""
from nativecut112 import *
import consumers112 as cs
def run():
    cs.mc.cpu_only()
    legacy=F/'runs'/R2/'groups.jsonl'
    root=X/'checks/coverage-fixture'/digest(Path(__file__))[:10]
    cfg=procedure()
    layout,proof=bundle(LAYOUT,'A')
    native=native_input(layout['family']['native'])
    lines=[]
    with legacy.open('rb') as f:
        for line in f:
            lines.append(line)
            if json.loads(line)['commands']>=LAST:break
    reg=pin(root,dict(test=True,cut=655360,train=proof['raw'],legacy=sha(b''.join(lines)),scope='deliberate prefix truncation only'),
            [*C_CODE,*cs.CODE_READ,legacy,Path(__file__),OLD/'verified.json'])
    prior=cs.mc.unpack_controls(OLD)['goals']
    i=next(i+1 for i,g in enumerate(lines)if json.loads(g)['commands']>=655360)
    whole=trace([json.loads(r)for r in lines],native)
    tape=b''.join(lines[:whole['finished']])
    short=b''.join(lines[:i])
    first=goals_from(cfg,native,short)
    require(whole['finished']==4555 and whole['first']==prior['first'],'whole')
    detail=verify_goals(first,prior)
    require(first['covered']<960 and prior['covered']==960,'deficit')
    try:cs.mc.q4(map(json.loads,short.splitlines()),native,first)
    except ValueError as ex:require(str(ex)=='quartets','MC rejection')
    else:raise ValueError('incomplete MC accepted')
    full=cs.mc.q4(map(json.loads,tape.splitlines()),native,prior)
    cases={}
    for width in (6,18):
        t=cs.rd.choice_set(layout['family'],first,short,width)
        require(all(c['parent'] in first['first'] for r,c in t),'extended sample')
        cases[str(width)]=len(t)
    sim=dict(unseen=first['unseen'],goals=first,counts={R2:dict(groups=i)},native={})
    add,material=supplement(native,sim,tape,prior)
    reference=history112.fns()['native_choices'](native,(R2,(g if prior['first'].get(g['task'])==g['group'] else dict(task=None,group=g['group']) for g in map(json.loads,tape.splitlines()))))
    require(add=={k:v for k,v in reference.items()if k in first['unseen']},'full rule')
    result=dict(registration=reg,truncated=i,whole=whole['finished'],goals=detail,kept=first['covered'],mc_rejection=True,
                groups=len(full),short_choices=cases,missing_examples=material,extra=sha(pack(add)))
    save(root/'verified.json',result)
    print(name(root),i,first['covered'],detail['n_before'],detail['added'],len(add),cases)
if __name__=='__main__':run()
