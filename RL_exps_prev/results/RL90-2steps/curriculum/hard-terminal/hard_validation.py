"""Measure one-decision terminal utility of the chosen gates on independent internal states."""
from collections import Counter,defaultdict
import json
from hard_banks import HERE,FRESH,rows,put
from hard_data import Environment,level,step,clear
from hard_trials import P,nets,MODES
import torch
def main():
    torch.set_num_threads(1);fr=json.loads((HERE/'freeze.json').read_bytes());budget=json.loads((HERE/'physical-budget-v2.json').read_bytes());models=nets();totals=defaultdict(lambda:defaultdict(Counter));examples=[]
    for j in budget['validation_shards']:
        for i,r in enumerate(rows(FRESH/f'valid-{j:03}.jsonl')):
            case=json.loads((HERE/'branches'/f'val-{j:03}-{i:03}.json').read_bytes());assert case['geometry']==r['geometry'];t=r['tier']
            if not case['states']:continue
            e=Environment(level(r),health_period=2);h=(None,None);path=bytes.fromhex(case['path'])
            for st in case['states']:
                while e.steps<st['step']:h=step(e,path[e.steps])
                assert list(e.position)==st['position'] and list(h)==st['previous']
                o=st['W9'];succ={int(a):v['terminal'][0]=='SUCCESS' for a,v in st['actions'].items()}
                for k in MODES:
                    pred=P.estimate(models[k],e.view,h);assert pred[-1]==o
                    selected=int(P.scores(pred,fr['arms'][k]['gate']).argmax());assert selected in succ
                    for category in (t,'all'):
                        c=totals[k][category];c['forks']+=1;c['W9_B']+=succ[o];c['selected_B']+=succ[selected];c['changes']+=selected!=o
                        c['gains']+=succ[selected] and not succ[o];c['losses']+=succ[o] and not succ[selected];c['potential_rescues']+=not succ[o] and any(succ.values());c['potential_losses']+=succ[o] and not all(succ.values())
                    if succ[selected]!=succ[o]:examples.append([r['geometry'],t,st['step'],k,o,selected,succ[o],succ[selected]])
            clear();P.public.cache_clear()
    put(HERE/'validation-one-change.json',dict(counts=totals,discordant=examples,scope='Each chosen single forced action is followed by unmodified W9 to actual terminal. Multiple forks can belong to the same map. The separate held episode table changes every eligible decision on its live trajectory.'))
if __name__=='__main__':main()
