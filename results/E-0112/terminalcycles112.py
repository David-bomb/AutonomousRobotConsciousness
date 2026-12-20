"""M-11 on the two frozen M1 endpoints. Check each failure period against stored commands and the physical replay."""
from scope112 import *
import cutlist112
from collections import Counter
import stageledger112 as ledger
ENTRY=Path(__file__);BASE=X/'checks/terminal-cycles'/digest(ENTRY)[:10]
REPLAY=X/'checks/frozen'/digest(X/'freeze112.py')[:10]
def examine(tags,trips,skills):
    table={r['name']:r for r in tags['rows']}
    require(table.keys()==trips.keys()==skills.keys(),'dev identity')
    totals=Counter();out={};modes=Counter()
    for k,t in sorted(table.items()):
        r=trips[k];a=t['prefix'];n=t['period'];m=t['cycle_steps']
        require((r['steps'],r['refuels'],r['repairs'],r['status'],r['bumps'],r['actual_return'])==
            (t['steps'],t['visit_F'],t['visit_R'],t['status'],t['bumps'],t['reward']),'tape')
        require(m==r['steps']-a and (not n)==(m==0)and t['unique']==a+n and
            r['commands'][a:]==(t['cycle_actions']*(t['repeats']+1))[:m],'period')
        kind='win'if r['success']else'cycle'if n else'failure'
        require(not (r['success']and n),'cycle win')
        totals.update(maps=1,won=r['success'],commands=r['steps'],bumps=r['bumps'],start=a,cyclic_steps=m,
                      repeated_inputs=m-n,unique=a+n,loops=bool(n),stuck=n==1,driving=n>1,
                      F=t['visit_F'],R=t['visit_R'],in_F=t['cyclic_F'],in_R=t['cyclic_R'],**{r['status']:1})
        modes[skills[k]+'/'+kind]+=1
        out[k]=dict(t,skill=skills[k],mode=kind)
    require(tags['commands']==totals['commands']==totals['start']+totals['cyclic_steps']and
       totals['won']==tags['wins']and totals['unique']==tags['unique'],'totals')
    return out,dict(stats=totals,counts=modes,longest=max(out.values(),key=lambda z:z['steps']))
def run():
    doc=ledger.BASE/'M1.json';chain=read(doc);t=chain['stages']['M1'];p=D/t['source'];require(digest(p)==t['seal'],'source')
    v=read(p);paired=v['pair']['maps']
    a=REPLAY/'control/replay.json';b=REPLAY/'A.json'
    require(digest(a)==read(REPLAY/'control/verified.json')['stats']and digest(b)==digest(REPLAY/'B.json')==read(REPLAY/'verified.json')['replay'],'frozen')
    x,o=examine(read(a),{q['id']:q['former']for q in paired},chain['skills'])
    y,u=examine(read(b),{q['id']:q['rebuilt']for q in paired},chain['skills'])
    groups=Counter();table={};transitions=Counter()
    for key in sorted(x):
        l=x[key];r=y[key];loss=l['mode']=='win'and r['mode']!='win'
        groups[l['mode']+'/'+r['mode']]+=1
        if loss:transitions[r['skill']+'/'+r['mode']+'/'+r['status']]+=1
        table[key]=dict(old=l,current=r,first=t['comparison']['first'].get(key),loss=loss)
    require(sum(transitions.values())==len(t['comparison']['lost']),'lost')
    h=save(BASE/'by-map.json',table)
    record=dict(code=digest(ENTRY),evidence=digest(doc),detail=h,archive=o,current=u,pairs=groups,losses=transitions,
      interpretation='Period measured on public inputs. Cyclic steps include the first lap. No steps excluded.')
    print(name(BASE),save(BASE/'verified.json',record),groups,transitions)
if __name__=='__main__':run()
