"""Outcome-blind fixed prefix for progress reporting; never used to select thresholds or gates."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys
from rev_banks import HERE,put
def main():
    n=int(sys.argv[1]);agg=Counter();cells=defaultdict(set)
    for j in range(n):
        for i in range(100):
            r=json.loads((HERE/'branches'/f'fit-{j:03}-{i:03}.json').read_bytes());agg['maps']+=1;agg['steps']+=r['terminal'][5];agg.update(r['counts'])
            for rec in r['states']:
                k=rec['kind'];y=rec['reward_change'];out=['loss','unchanged','gain'][y+1];agg[k+'_'+out]+=1;cells[k+'_'+out].add(r['geometry'])
    result=dict(events=agg,distinct_maps={k:len(v) for k,v in cells.items()});put(HERE/f'prefix-{100*n}.json',result);print(result,flush=True)
if __name__=='__main__':main()
