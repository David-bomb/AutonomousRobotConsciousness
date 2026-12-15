"""Replay every recorded final command with the canonical environment and inspect discordant routes."""
import argparse,json
from banks_delay import HERE,lines,save
from analyze_rides import results,summary
from native_delay import oracle,INF
from physical_delay import env,MOVES,Status
def audit(bank):
    rows=results(HERE/('runs-student-'+bank));maps=lines(HERE/(bank+'-maps.jsonl'));assert len(rows)==len(maps)==100
    sums=summary(rows);save(HERE/('student-'+bank+'-results.json'),sums);counts={n:0 for n in sums};blocked={n:0 for n in sums};witness=[];full=[];interventions=[]
    for i,(r,row) in enumerate(zip(maps,rows)):
        assert row['index']==i and row['geometry']==r['geometry'];trips=row['trips'];out={};checked={}
        relevant={n for n,t in trips.items() if (t['outcome']=='SUCCESS')!=(trips['wave9']['outcome']=='SUCCESS')};firsts={}
        for n in relevant:
            aa=bytes.fromhex(trips[n]['actions']);bb=bytes.fromhex(trips['wave9']['actions']);firsts[n]=next(k for k,(u,v) in enumerate(zip(aa,bb)) if u!=v)
        ordered=['wave9',*sorted(relevant),*[n for n in trips if n!='wave9' and n not in relevant]]
        details={};first_change_by_path={};blocked_by_path={}
        for n in ordered:
            t=trips[n]
            aa=bytes.fromhex(t['actions']);counts[n]+=len(aa)
            if aa in checked:
                observed=checked[aa]
                if n in relevant and aa in details:out[n]=details[aa]
            else:
                e=env(r);lost=None;split={};attempts=0;concern=n in relevant or n=='wave9' and relevant
                for j,a in enumerate(aa):
                    assert e.status==Status.RUNNING
                    if t['changes'] and j==t['changes'][0][0]:
                        b=t['changes'][0][1];o=oracle(r,e)<INF
                        first_change_by_path[aa]=dict(step=j,stage='after-service' if e.refuels or e.repairs else 'early',fuel_gap=e.fuel-e.view.fuel_distance,repair_gap=2*e.health-e.view.repair_distance,parent=b,chosen=a,parent_viable=bool(o[b,0]),chosen_viable=bool(o[a,0]),parent_delay_count=int(o[b].sum()),chosen_delay_count=int(o[a].sum()))
                    if concern and (lost is None or j in firsts.values()):
                        o=oracle(r,e);viable=o[:,0]<INF
                        detail=dict(step=j,position=list(e.position),fuel=e.fuel,health=e.health,F=e.view.fuel_distance,R=e.view.repair_distance,fuel_gap=e.fuel-e.view.fuel_distance,stage='after-service' if e.refuels or e.repairs else 'early',actual=a,viable_actions=viable.tolist(),true_curve_bits=[sum(int(v)<<k for k,v in enumerate(rr)) for rr in o<INF])
                        if lost is None and viable.any() and not viable[a]:lost=detail
                        if j in firsts.values():split[j]=detail
                    e.step(MOVES[a]);attempts+=not e.moved
                observed=dict(outcome=e.status.name,length=e.steps,fuel=e.fuel,health=e.health,refuels=e.refuels,repairs=e.repairs);checked[aa]=observed;blocked_by_path[aa]=attempts
                if concern:
                    out[n]=dict(first_irreversible=lost,first_divergence_states=split,final=observed);details[aa]=out[n]
            assert all(observed[k]==t[k] for k in observed),(i,n,observed,t)
            blocked[n]+=blocked_by_path[aa]
            if t['changes']:
                interventions.append(dict(arm=n,index=i,geometry=r['geometry'],outcome=t['outcome'],parent_outcome=trips['wave9']['outcome'],**first_change_by_path[aa]))
        if relevant:witness.append(dict(index=i,geometry=r['geometry'],tier=r['tier'],discordant=sorted(relevant),first_divergence=firsts,paths=out))
        full.append(json.dumps(row,separators=(',',':')))
    (HERE/(bank+'-routes.jsonl')).write_text('\n'.join(full)+'\n',encoding='utf8',newline='\n')
    save(HERE/(bank+'-physics.json'),dict(maps=len(rows),canonical_commands=counts,blocked_commands_in_logged_trajectories=blocked,all_outcomes_and_terminal_stocks_agree=True,discordant_cases=witness,first_interventions=interventions));return sums
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('banks',nargs='+');p=parser.parse_args()
    for bank in p.banks:audit(bank)
