"""Count genuine joint rescues directly from committed fit terminals without opening validation data."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import json,time
from rev_banks import HERE,FIT,put,sha
def main():
    folder=HERE/'branches'
    while len(list(folder.glob('fit-*.json')))!=3200:time.sleep(5)
    out=HERE/'fit-only-gate.json'
    if out.exists():return
    c=Counter();distinct=defaultdict(set);shards=set();tiers=set();won=0
    for j in FIT:
        for i in range(100):
            r=json.loads((folder/f'fit-{j:03}-{i:03}.json').read_bytes());old=r['terminal'][0]=='SUCCESS';won+=old
            for z in r['states']:
                value=int(z['terminal_reverse'][0]=='SUCCESS')-int(old);assert value==z['reward_change']
                effect=['loss','tie','gain'][value+1];k=z['kind']+'_'+effect;c[k]+=1;distinct[k].add(r['geometry'])
                if z['kind']=='joint' and value==1:shards.add(j);tiers.add(r['tier'])
    qualify=len(distinct['joint_gain'])>=12 and len(shards)>=3 and len(tiers)>=2
    put(out,dict(recorded_utc=datetime.now(timezone.utc).isoformat(),fit_maps=3200,stock_successes=won,paired=c,distinct_maps={k:len(v) for k,v in distinct.items()},joint_rescue_ids=sorted(distinct['joint_gain']),joint_rescue_shards=sorted(shards),joint_rescue_tiers=sorted(tiers),eligible=qualify,registration=sha(HERE/'registration.json'),used_validation=False))
if __name__=='__main__':main()
