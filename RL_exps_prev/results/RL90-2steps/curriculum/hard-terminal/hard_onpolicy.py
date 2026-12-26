"""Verify student-visited training prefixes and separate shared-prefix forks from new trajectories."""
from collections import Counter,defaultdict
import json
from hard_banks import HERE,FRESH,rows,put,sha
import hard_policy as P
from hard_verify import stock,Environment,level,Status
import torch
def main():
    torch.set_num_threads(1);payload=(HERE/'provisional.pt').read_bytes();ts=defaultdict(Counter);data=[]
    for j in (16,17):
        for i,row in enumerate(rows(FRESH/f'train-{j:03}.jsonl')):
            rec=json.loads((HERE/'branches'/f'student-{j:03}-{i:03}.json').read_bytes());assert row['geometry']==rec['geometry']
            trace=bytes.fromhex(rec['path']);c=P.load(payload);w=stock();e=Environment(level(row),health_period=2);first=None
            for a in trace[:28]:
                a0=int(w.scores(e.view).argmax());actual=c.choose(e.view);assert P.MOVES.index(actual)==a
                if first is None and a!=a0:first=e.steps
                e.step(actual)
            states=rec['states'];flags=[bool(first is not None and st['step']>first) for st in states];changed=[st['step'] for st,f in zip(states,flags) if f]
            for k in (row['tier'],'all'):
                h=ts[k];h['maps']+=1;h['prefix_disagreements']+=first is not None;h['recorded_forks']+=len(states);h['changed_prefix_forks']+=sum(flags);h['changed_prefix_maps']+=bool(changed);h['student_successes']+=rec['terminal'][0]=='SUCCESS'
            data.append(dict(geometry=row['geometry'],tier=row['tier'],first_disagreement=first,changed_prefix_forks=changed))
    put(HERE/'student-state-audit.json',dict(provisional=sha(HERE/'provisional.pt'),counts=ts,maps=data))
if __name__=='__main__':main()
