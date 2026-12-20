"""Post-hoc E-0111 comparison of frozen commands on existing dev records only."""
from summarize111 import *
def compare(src,keys):
    for k in keys:
        v=src[k]
        filesame(D/v['path'],v['weights'])
        filesame((D/v['path']).parent/'dev/rides.json',v['rides'])
    data=[paths(D/src[k]['path']) for k in keys]
    before,teach,fit,end=data
    assert all(fit[i]==end[i] for i in ids)
    def row(i):
        base,teacher,student=(d[i]for d in (before,teach,end))
        x,y,z=(r['commands'] for r in (base,teacher,student))
        return dict(first=[x[0],y[0],z[0]],base_won=base['success'],teacher_won=teacher['success'],student_won=student['success'],
                    changed=z!=x,same_first=z[0]==x[0],copied_first=z[0]==y[0],teacher_diff=y[0]!=x[0],
                    first_teacher_split=next((j+1 for j,(u,v)in enumerate(zip(y,z))if u!=v),None),
                    service=[r['services']for r in (base,teacher,student)],status=[r['status']for r in (base,teacher,student)],
                    steps=[r['steps']for r in (base,teacher,student)])
    items={i:row(i)for i in sorted(ids)}
    def indices(f):return [k for k,r in items.items()if f(r)]
    maps=dict(teacher=indices(lambda r:r['teacher_diff']),transfer=indices(lambda r:r['teacher_diff']and r['copied_first']),
              changed=indices(lambda r:r['changed']),start=indices(lambda r:not r['same_first']),
              later_only=indices(lambda r:r['same_first']and r['changed']),
              unique_teacher_wins=indices(lambda r:r['teacher_won']and not r['base_won']),
              passed=indices(lambda r:r['teacher_won']and not r['base_won']and r['student_won']))
    assert not maps['later_only']
    detour={i:v for i,v in items.items()if cls.get(i)=='detour'}
    assert len(detour)==8
    return dict(models=keys,hashes=[src[k]['weights']for k in keys],metrics={k:len(v)for k,v in maps.items()},ids=maps,detour=detour)
def main():
    c=read(X/'complete.json')
    for f,h in c['files'].items():filesame(D/f,h)
    out={}
    for a in arms:
        z=read(X/'results'/f'{a}.json')
        out[a]={s:compare(z['scores'],['RN49','U_'+s[0],'E50_'+s,'M1_'+s]) for s in ['fa','aa','ga','oa']}
        print(a,out[a]['oa']['metrics'],[(k,v['first_teacher_split'],v['status']) for k,v in out[a]['oa']['detour'].items()if v['teacher_won'] and not v['student_won']])
    print(bind(X/'handoff.json',dict(complete=digest(X/'complete.json'),source=digest(X/'handoff111.py'),by_arm=out)))
if __name__=='__main__':main()
