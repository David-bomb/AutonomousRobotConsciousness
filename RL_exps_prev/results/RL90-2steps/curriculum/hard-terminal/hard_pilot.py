from collections import Counter
import json,sys
from hard_data import HERE,jobs,put
def main():
    n=Counter();breakdown={};examples=[];inventory={}
    for mode,j,i in jobs('pilot'):
        f=HERE/'branches'/f'{mode}-{j:03}-{i:03}.json';r=json.loads(f.read_bytes());t=r['tier'];arm='H4' if t=='H4' else 'H1-H3';c=breakdown.setdefault(arm,Counter())
        c['geometries']+=1;c['w9_B']+=r['terminal'][0]=='SUCCESS';n[t]+=1
        pairable=False;save=False;lose=False
        for st in r['states']:
            success={a:rec['terminal'][0]=='SUCCESS' for a,rec in st['actions'].items()};base=success[str(st['W9'])]
            wins=not base and any(success.values());loss=base and not all(success.values())
            c['forks']+=1;c['physical_branches']+=len(success);c['gain_forks']+=wins;c['loss_forks']+=loss
            pairable|=wins or loss;save|=wins;lose|=loss
            if wins or loss:examples.append(dict(geometry=r['geometry'],tier=t,step=st['step'],W9=st['W9'],outcomes=success))
        c['maps_with_different_action_outcome']+=pairable;c['salvage_maps']+=save;c['vulnerable_maps']+=lose
        inventory[f.name]=r['geometry']
    assert n['H4']==sum(n.values())-n['H4']==32
    put(HERE/'pilot.json',dict(tiers=n,results=breakdown,forks_with_different_outcomes=examples,files=inventory))
    print(n,breakdown,flush=True)
if __name__=='__main__':main()
