"""Count physically salvageable incumbent failures at the latest possible first intervention."""
from collections import Counter
import json
from banks import HERE,bank,save
from common import env,advance,first_policy

def main():
    info={};examples=[]
    for split in ('original','fit'):
        maps=bank(split);rows=list(map(json.loads,(HERE/(split+'-base.jsonl')).read_bytes().splitlines()));tot=Counter()
        for r in rows:
            tot['n']+=1
            if r['base']['outcome']=='SUCCESS':tot['success']+=1;continue
            t=r['first_loss'];seq=bytes.fromhex(r['base']['actions']);q=env(maps[r['index']]);near=None
            if t is None:continue
            for k in range(t+1):
                v=q.view
                if near is None and max(abs(v.dx),abs(v.dy))<=8 and min(first_policy.coverage(v.memory))>=9:near=k
                if k<t:advance(q,seq[k])
            both=bool(q.refuels and q.repairs);public=min(first_policy.coverage(q.view.memory))>=9
            tot['after_actual_both']+=both;tot['public_station_coverage']+=public;tot['public_and_near_B']+=near is not None
            examples.append(dict(split=split,geometry=r['geometry'],last_viable=t,after_services=both,public_coverage=public,first_public_near_B=near))
        for key in ('after_actual_both','public_station_coverage','public_and_near_B'):tot['upper_'+key]=tot['success']+tot[key]
        info[split]=tot
    save(HERE/'train-ceiling.json',dict(method='A failed run can only be rescued if the first change can occur no later than its last viable true-map state. Count an ideal full-map continuation from that point as successful.',banks=info,cases=examples));print('training ceilings',info,flush=True)
if __name__=='__main__':main()
