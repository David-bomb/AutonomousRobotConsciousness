"""Aggregate all training counterfactuals, retaining successes, losses and unchanged failures."""
import json
from banks import HERE,save,digest
from measure import summary
def main():
    cohort=json.loads((HERE/'critical-cohort.json').read_bytes());rows=[];results={};examples=[]
    for k,group in enumerate(cohort):
        rr=json.loads((HERE/'critical-physical'/f'{k:03}.json').read_bytes());assert len(rr)==2
        for j,(source,trip) in enumerate(zip(group,rr)):
            assert trip['index']==source['index'] and trip['step']==source['step'];rows.append(dict(pair=k,kind='last-viable' if j==0 else 'success-control',source=source,**trip))
    for group,pred in [('all',lambda r:True),('last-viable',lambda r:r['kind']=='last-viable'),('success-control',lambda r:r['kind']=='success-control'),('last-viable-H4',lambda r:r['kind']=='last-viable' and r['source']['tier']==4),('positive-H4',lambda r:r['kind']=='success-control' and r['source']['tier']==4),('last-viable-head-validation',lambda r:r['kind']=='last-viable' and r['source']['held_from_head_fit']),('last-viable-earlier-600',lambda r:r['kind']=='last-viable' and r['index']<600),('last-viable-later-599',lambda r:r['kind']=='last-viable' and r['index']>=6800)]:
        rr=[r for r in rows if pred(r)];results[group]={n:summary([r['routes'][n] for r in rr],[r['routes']['parent'] for r in rr]) for n in ('parent','ordinary','family')};results[group]['n']=len(rr)
    for r in rows:
        for arm in ('ordinary','family'):
            p=r['routes']['parent'];z=r['routes'][arm];
            if z['changes']:examples.append(dict(pair=r['pair'],kind=r['kind'],index=r['index'],step=r['step'],tier=r['source']['tier'],geometry=r['geometry'],arm=arm,base=p['outcome'],candidate=z['outcome'],overrides=len(z['changes']),first=z['changes'][0]))
    dst=HERE/'critical-routes.jsonl';dst.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows),encoding='utf8',newline='\n');save(HERE/'critical-results.json',dict(source=digest(dst),sets=results));save(HERE/'critical-witnesses.json',examples);print('critical',[ (n,[(a,d[a]['success']) for a in ('parent','ordinary','family')]) for n,d in results.items()],flush=True)
if __name__=='__main__':main()
