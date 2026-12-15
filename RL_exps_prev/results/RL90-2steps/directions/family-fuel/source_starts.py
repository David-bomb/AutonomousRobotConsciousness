"""Secondary full starts on source geometries withheld from both new heads and their fixed spatial trunk."""
import argparse,json,random
from collections import Counter,defaultdict
from banks import HERE,SOURCE,lines,save,digest
from paired_routes import episode
from fuel_policy_local import make
def register(rows):
    rng=random.Random(891132719);by=defaultdict(list)
    for i in range(10000,10800):by[rows[i]['tier']].append(i)
    indices=sorted(i for tier in sorted(by) for i in rng.sample(by[tier],min(100,len(by[tier]))));save(HERE/'source-starts-registration.json',dict(source=digest(SOURCE),indices=indices,geometries=[rows[i]['geometry'] for i in indices],tiers=dict(Counter(rows[i]['tier'] for i in indices)),purpose='Secondary physical validation on training-source layouts excluded from both the common trunk fit and new-head fit. No threshold selection.'));print('secondary registration',len(indices),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','run','sum']);p.add_argument('--start',type=int,default=0);p.add_argument('--every',type=int,default=1);a=p.parse_args();rows=lines(SOURCE)
    if a.mode=='register':return register(rows)
    reg=json.loads((HERE/'source-starts-registration.json').read_bytes());f=json.loads((HERE/'freeze.json').read_bytes());options={'parent':None,**{n:make(n,f['preset']) for n in ('ordinary','family')}};out=HERE/'source-starts';out.mkdir(exist_ok=True)
    if a.mode=='sum':
        from measure import summary
        data=[json.loads((out/f'{i:05}.json').read_bytes()) for i in reg['indices']];p=HERE/'source-starts.jsonl';p.write_text(''.join(json.dumps(z,separators=(',',':'))+'\n' for z in data),encoding='utf8',newline='\n');ss={}
        for n in options:
            ss[n]={}
            for group in ['all','H1','H2','H3','H4']:
                sub=[z for z in data if group=='all' or z['tier']==group];result=summary([z['trips'][n] for z in sub],[z['trips']['parent'] for z in sub]);result['n']=len(sub)
                for key in ('rescued','lost','changed'):result[key+'_source_indices']=[sub[i]['index'] for i in result[key]]
                ss[n][group]=result
        save(HERE/'source-starts-summary.json',dict(source=digest(p),arms=ss));print('source',[(n,v['all']['success']) for n,v in ss.items()],flush=True);return
    for j in range(a.start,len(reg['indices']),a.every):
        i=reg['indices'][j];dest=out/f'{i:05}.json';r=rows[i];assert r['geometry']==reg['geometries'][j]
        if dest.exists():continue
        trips=episode(r,options);dest.write_text(json.dumps(dict(index=i,geometry=r['geometry'],tier=r['tier'],family=r['family'],trips=trips),separators=(',',':')))
        if j%20 in (0,1):print('source',j,flush=True)
if __name__=='__main__':main()
