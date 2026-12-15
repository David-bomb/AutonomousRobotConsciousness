"""Post-freeze diagnosis only: was a real finish still possible at the family's first changed move?"""
from importlib import import_module
import json
from register_test import HERE,DIP,lines,save,digest
from ride_test import env,clone,MOVES,Status
Teacher=import_module('results.RL-2steps.shared.teacher').Teacher
def main():
    key=json.loads((HERE/'freeze.json').read_bytes())['preset'];res=[]
    for bank in ('pick','first','second'):
        maps=lines(HERE/(bank+'-maps.jsonl'));raw=lines(HERE/(bank+'-routes.jsonl'))
        for i,(m,r) in enumerate(zip(maps,raw)):
            d=r['trips']['family-'+key]
            if not d['changes']:continue
            first=d['changes'][0][0];ed={v[0]:v for v in d['changes']};aa=bytes.fromhex(d['actions']);e=env(m);teach=Teacher(e.level);loss=None;detail=None
            for t,a in enumerate(aa):
                q=teach.scores(e);viable=q<10**8
                if loss is None and viable.any() and not viable[a]:loss=dict(step=t,position=e.position,action=a,legal_finishing_actions=viable.nonzero()[0].tolist(),changed=t in ed,fuel=e.fuel,health=e.health,F=e.view.fuel_distance,R=e.view.repair_distance)
                if t==first:
                    before,selected=ed[t][1:3];seq=bytearray();check=None
                    if viable[selected]:
                        c=clone(e);c.step(MOVES[selected]);seq.append(selected)
                        while c.status==Status.RUNNING:
                            qq=teach.scores(c);assert qq.min()<10**8;j=int(qq.argmin());c.step(MOVES[j]);seq.append(j)
                        assert c.status==Status.SUCCESS;check=c.status.name
                    detail=dict(step=t,position=e.position,state_can_finish=bool(viable.any()),wave9_can_finish=bool(viable[before]),alternative_can_finish=bool(viable[selected]),real_teacher_finish=check,physical_solution_from_alternative=seq.hex(),viable_actions=viable.nonzero()[0].tolist())
                if t>first and loss:break
                e.step(MOVES[a])
            res.append(dict(bank=bank,index=i,geometry=m['geometry'],family_outcome=d['outcome'],first=detail,first_avoidable_loss=loss))
    save(HERE/'failure-viability.json',dict(role='Privileged diagnostic replay after all principal actions were fixed; not a controller input or threshold selection.',teacher_sha=digest(DIP/'results/RL-2steps/shared/teacher.py'),cases=res));print([(r['bank'],r['index'],r['first']['alternative_can_finish'],r['first_avoidable_loss']['step'] if r['first_avoidable_loss'] else None) for r in res],flush=True)
if __name__=='__main__':main()
