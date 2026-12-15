"""Apply the frozen gate from reset to all 1,199 source wave9 trips used to locate critical states."""
import json
from banks import HERE,SOURCE,lines,save,digest
from data import logs,validate_index
from physical import env
from fast_critical import branch
from fuel_policy_local import make
from measure import summary
def main():
    rr=lines(SOURCE);logged=logs();key=json.loads((HERE/'freeze.json').read_bytes())['preset'];policies={n:make(n,key) for n in ('ordinary','family')};out=HERE/'original-starts';out.mkdir(exist_ok=True);records=[]
    for pos,(i,z) in enumerate(sorted(logged.items())):
        path=out/f'{i:05}.json';m=rr[i]
        if path.exists():rec=json.loads(path.read_bytes())
        else:
            known=bytes.fromhex(z['base']['actions']);trips=branch(m,env(m),(None,None),known,policies);assert trips['parent']['outcome']==z['base']['outcome'];rec=dict(index=i,geometry=m['geometry'],tier=m['tier'],head_validation=validate_index(i),trips=trips);tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(rec,separators=(',',':')));tmp.replace(path)
        records.append(rec)
        if pos%100==0:print('original starts',pos,flush=True)
    p=HERE/'original-starts.jsonl';p.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in records),encoding='utf8',newline='\n');sets={}
    for label,sub in [('all',records),('head-validation',[r for r in records if r['head_validation']]),('H4',[r for r in records if r['tier']=='H4']),('original-600',[r for r in records if r['index']<600]),('subsequent-599',[r for r in records if r['index']>=6800])]:
        tab={}
        for arm in ['parent',*policies]:
            d=summary([r['trips'][arm] for r in sub],[r['trips']['parent'] for r in sub]);
            for n in ('rescued','lost','changed'):d[n+'_source_indices']=[sub[i]['index'] for i in d[n]]
            tab[arm]=d
        sets[label]=dict(n=len(sub),arms=tab)
    save(HERE/'original-starts-summary.json',dict(source=digest(p),sets=sets));print('original full',[(k,z['success']) for k,z in sets['all']['arms'].items()],flush=True)
if __name__=='__main__':main()
