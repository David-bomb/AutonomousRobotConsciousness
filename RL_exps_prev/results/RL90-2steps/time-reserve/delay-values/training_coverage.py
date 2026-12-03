"""Count independent geometries and physical critical/success exposure in actual parent proposals."""
import json
from collections import Counter
import numpy as np
from banks_delay import HERE,save
def main():
    raw=sorted((HERE/'onpolicy').glob('*.json'));assert len(raw)==1600
    groups={}
    for title,sel in [('first800-in-pair-fit',lambda j:j<8),('next800-logged',lambda j:j>=8)]:
        stats=Counter();tiers=Counter();ids=set()
        for f in raw:
            if not sel(int(f.stem.split('-')[0])):continue
            r=json.loads(f.read_bytes());ids.add(r['geometry']);stats['starts']+=1;stats[r['outcome']]+=1;stats['physical_steps']+=len(r['actions'])//2;tiers[r['tier']]+=1;first=r['first_event']
            if first:
                stats['identified_first_irreversible']+=1;early=first['refuels']+first['repairs']==0;stats['early' if early else 'after-service']+=1
                if early and first['fuel']-first['F']>8:stats['early-wide']+=1
        groups[title]=dict(counts=dict(stats),tiers=dict(tiers),unique=len(ids))
    st=Counter()
    for f in sorted((HERE/'extra-proposals').glob('*.npz')):
        with np.load(f) as d:
            y=d['y'];m=d['m'];base=m[:,8];v=y[np.arange(len(y)),base];leg=((m[:,9,None]>>np.arange(8))&1).astype(bool)
            st['geometries']+=len(d['geometry']);st['physical_parent_queries']+=len(y);st['base_nonviable_with_viable_alternative']+=int((((v&1)==0)&((y&1)>0).any(1)).sum());st['base_viable_with_nonviable_alternative']+=int((((v&1)>0)&(((y&1)==0)&leg).any(1)).sum());st['margin_better_alternative']+=int(((y&~v[:,None])!=0).any(1).sum())
    save(HERE/'training-coverage.json',dict(actual_starts=groups,independent_new_w9_queries=dict(st)))
if __name__=='__main__':main()
