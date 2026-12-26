"""Identify the first public gate condition at each saved last-viable mistake and paired success."""
import json
from collections import Counter,defaultdict
from banks import HERE,SOURCE,lines,save
from physical import env,MOVES
from data import logs
from fuel_policy_local import make,feasibility,probabilities,np
from maze.grid import destination
def main():
    cohort=json.loads((HERE/'critical-cohort.json').read_bytes());rows=lines(SOURCE);src=logs();key=json.loads((HERE/'freeze.json').read_bytes())['preset'];policies={n:make(n,key) for n in ('ordinary','family')};counts=defaultdict(Counter);examples=[]
    for group in cohort:
        for pos,z in enumerate(group):
            i=z['index'];step=z['step'];r=rows[i];e=env(r);h=None,None;aa=bytes.fromhex(src[i]['base']['actions']);b=aa[step]
            for j in aa[:step]:h=e.view.fuel_distance,e.view.repair_distance;e.step(MOVES[j])
            v=e.view;df=v.fuel_distance;gap=v.fuel-df;allowed,cert,lb=feasibility(v,h);kind='last-viable' if pos==0 else 'positive-control';wt=2*v.health-1
            for n,rule in policies.items():
                slack,conf,gain,need,repair=rule.config;q=probabilities(n,v,h);best=int(np.argmax(np.where(allowed,q,-2)));a=rule.decide(v,h,b)
                conditions=[(0<=gap<=slack,'fuel-slack'),(df>0,'at-F'),(wt>=df,'health-before-F'),(wt-v.repair_distance>=repair,'repair-slack'),(not cert,'existing-certified-route'),(allowed.any(),'no-optimistic-completion'),(need!=2 or lb>v.fuel,'goal-lower-bound'),(best!=b,'same-chosen-direction'),(q[best]>=conf,'candidate-confidence'),(q[best]-q[b]>=gain,'advantage-over-wave9')];reason=next((s for valid,s in conditions if not valid),'overridden');assert (reason=='overridden')==(a!=b)
                for g in [kind,kind+'-'+r['tier']]:counts[n+'/'+g][reason]+=1
                if pos==0:examples.append(dict(index=i,geometry=r['geometry'],tier=r['tier'],step=step,arm=n,reason=reason,fuel_gap=gap,health=v.health,goal_lb=lb,parent=b,best=best,actual=a,prob_parent=round(float(q[b]),5),prob_best=round(float(q[best]),5),true_delta=[e._lengths['F'].get(destination(e.level.grid,e.position,MOVES[x]),df+999)-df for x in [b,best]]))
    save(HERE/'gate-diagnosis.json',dict(first_unsatisfied_condition={k:dict(v) for k,v in counts.items()},last_states=examples));print('gate',dict(counts['family/last-viable']),flush=True)
if __name__=='__main__':main()
