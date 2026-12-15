"""Apply the registered shared pick rule and record every map-paired physical outcome."""
import argparse,json
from collections import Counter
from register_test import HERE,PARENT,lines,digest,save
from mandatory_policy import PRE
def summ(rr,name,baseline='parent'):
    win=[];loss=[];changed=[];out=Counter();edits=0;tiers=Counter()
    for r in rr:
        a,b=r['trips'][name],r['trips'][baseline];i=r['index'];ok=a['outcome']=='SUCCESS';was=b['outcome']=='SUCCESS';out[a['outcome']]+=1;edits+=len(a['changes']);tiers[r['tier']]+=ok
        if ok and not was:win.append(i)
        if was and not ok:loss.append(i)
        if a['actions']!=b['actions']:changed.append(i)
    return dict(success=out['SUCCESS'],rescued=win,lost=loss,net=len(win)-len(loss),changed=changed,edits=edits,outcomes=dict(out),tiers=dict(tiers))
def main():
    p=argparse.ArgumentParser();p.add_argument('bank',choices=['pick','first','second']);a=p.parse_args();m=lines(HERE/(a.bank+'-maps.jsonl'));rs=[json.loads((HERE/('runs-'+a.bank)/f'{i:03}.json').read_bytes()) for i in range(100)];assert all(z['geometry']==r['geometry'] for z,r in zip(m,rs));out=HERE/(a.bank+'-routes.jsonl');out.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rs),encoding='utf8',newline='\n');ss={n:summ(rs,n) for n in rs[0]['trips']};save(HERE/(a.bank+'-summary.json'),dict(source=digest(out),arms=ss))
    if a.bank=='pick':
        assert not(HERE/'freeze.json').exists()
        def rank(k):
            d=[ss[n+'-'+k] for n in ('ordinary','family')];return [sum(z['net'] for z in d),min(z['net'] for z in d),-sum(len(z['lost']) for z in d),-sum(len(z['changed']) for z in d)]
        best=max(PRE,key=rank);save(HERE/'freeze.json',dict(preset=best,cutoffs=PRE[best],parent=digest(PARENT/'freeze.json'),reference_seal=digest(PARENT/'seal.json'),registered=digest(HERE/'registration.json'),pick=digest(HERE/'pick-summary.json'),rankings={k:rank(k) for k in PRE},runtime={n:digest(HERE/n) for n in ('mandatory_policy.py','entry_test.py','first_refuel.py','fuel_gate.py')}));
        for name in ('family','ordinary','proof'):save(HERE/('selection.json' if name=='family' else name+'-selection.json'),dict(arm=name,freeze=digest(HERE/'freeze.json')))
    print(a.bank,[(k,z['success'],len(z['rescued']),len(z['lost'])) for k,z in ss.items()],flush=True)
if __name__=='__main__':main()
