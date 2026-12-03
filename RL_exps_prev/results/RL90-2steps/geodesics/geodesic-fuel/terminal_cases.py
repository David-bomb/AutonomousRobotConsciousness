from collections import Counter,defaultdict
from common import HERE,read,write
from audit import Ledger

def main():
    counts=Counter();slacks=defaultdict(Counter);examples=defaultdict(list)
    for file in sorted((HERE/'terminal').glob('*.json')):
        r=read(file);native=read(HERE/'train'/(r['name']+'.json'));state=next(s for s in native['states'] if s['step']==r['step'])
        slack=state['view'][7]-state['view'][5];true=set(r['actual_down']);measured=set(map(int,r['trips']));assert true<=measured
        won={int(a) for a,z in r['trips'].items() if z['outcome']=='SUCCESS'};other=measured-true;tag=[]
        if len(true)>1:counts['multiple_true_descents']+=1
        if won&true and true-won:tag.append('different_returns_of_true_descents')
        if won&other and not won&true:tag.append('only_non_descent_finished')
        if won&true and other and not won&other:tag.append('only_true_descent_finished')
        if won&other:counts['a_non_descent_finished']+=1
        for k in tag:counts[k]+=1;slacks[str(slack)][k]+=1
        if not tag:continue
        ledger=Ledger(native['row']);_,start=ledger.replay(native['actions'],[r['step']+1]);initial=tuple(start[r['step']+1]['position']);details={}
        for a,z in r['trips'].items():
            pos=initial;first_f=first_r=None
            for t,d in enumerate(z['actions'],1):
                pos=ledger.next[pos][int(d)];c=ledger.grid[pos[1]][pos[0]]
                if c=='F' and first_f is None:first_f=[t,pos]
                if c=='R' and first_r is None:first_r=[t,pos]
            details[a]=dict(down=int(a) in true,next_f=ledger.df[ledger.next[initial][int(a)]],first_f_after=first_f,
                first_r_after=first_r,outcome=z['outcome'],steps_after=len(z['actions']))
        for k in tag:examples[k].append(dict(name=r['name'],geometry=r['geometry'],step=r['step'],stock=state['view'][7:9],
              gauge=state['view'][5:7],previous=state['previous'],baseline=r['own'],options=details))
    write(HERE/'terminal-cases.json',dict(counts=counts,by_slack=slacks,examples=examples));print('matched descents',counts,flush=True)
if __name__=='__main__':main()
