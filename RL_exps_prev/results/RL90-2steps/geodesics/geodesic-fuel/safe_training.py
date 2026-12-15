from collections import Counter
from common import HERE,read,write,restore,safe_gate,MOVES
from controller import equal_possible
from features import evidence
from data import spaced
from audit import Ledger

def main():
    counts=Counter();examples=[]
    for name,geo,_ in read(HERE/'train-order.json'):
        row=read(HERE/'train'/(name+'.json'));first=row['first'][0][0] if row['first'] else 10000000
        states=spaced([z for z in row['states'] if z['step']<first],42)+spaced([z for z in row['states'] if z['step']>=first],22)
        ledger=None;fired=set()
        for z in states:
            v=restore(z['view']);pair=tuple(z['previous']);a=z['wave9'];slack=v.fuel-v.fuel_distance
            if slack>1 or not safe_gate(v,1):continue
            counts['examined']+=1;e=evidence(v,pair)
            if a in e[7]:continue
            if slack==1 and equal_possible(v,pair,a):counts['level_retained']+=1;continue
            if ledger is None:ledger=Ledger(row['row'])
            nextpos=ledger.next[v.position][a];actual=ledger.df[nextpos]
            assert actual>v.fuel-1 and ledger.dg[v.position]>v.fuel and row['outcome']!='SUCCESS'
            counts['fired_slack_'+str(slack)]+=1
            counts['also_walk_rejected']+=a not in e[5];fired.add(slack)
            examples.append(dict(name=name,geometry=geo,step=z['step'],fuel=v.fuel,current_f=v.fuel_distance,actual_next_f=actual,
                outcome=row['outcome'],wave9=a,walk=e[5],simple=e[6],joint=e[7]))
        for slack in fired:counts['maps_slack_'+str(slack)]+=1
        counts['maps_any']+=bool(fired)
    write(HERE/'safe-training.json',dict(counts=counts,examples=examples));print('native safe certificates',counts,flush=True)
if __name__=='__main__':main()
