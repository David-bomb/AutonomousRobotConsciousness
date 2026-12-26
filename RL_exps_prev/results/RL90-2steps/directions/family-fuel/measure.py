"""Aggregate exact map-paired routes and freeze a single common intervention threshold."""
import argparse,json,math
from collections import Counter
from banks import HERE,SOURCE,SUITE,lines,save,digest
from fuel_policy_local import PRESETS
RUNTIME=('parent_fuel.py','fuel_policy_local.py','encoder.py','model.py','fuel_entry.py','spatial-init.pt','ordinary.pt','family.pt','fuel_fields.dll')
RULE='Choose one shared threshold by greatest mean net paired terminal gain, then greatest weaker-arm net, fewest combined lost baseline successes, and fewer physically changed trips; final tie in listed order.'
def register():save(HERE/'pick-rule.json',dict(rule=RULE,order=list(PRESETS),presets=PRESETS,fit_epochs=12,batch=1024,notes='The two fresh hundreds stay sealed until both weights and the common threshold are locked.'))
def summary(data,base):
    wins=[];losses=[];changes=[];out=Counter();ops=0;tiers={}
    for i,(candidate,before) in enumerate(zip(data,base)):
        ok=candidate['outcome']=='SUCCESS';was=before['outcome']=='SUCCESS';out[candidate['outcome']]+=1;ops+=len(candidate['changes'])
        if ok and not was:wins.append(i)
        if was and not ok:losses.append(i)
        if candidate['actions']!=before['actions']:changes.append(i)
    return dict(success=out['SUCCESS'],outcomes=dict(out),rescued=wins,lost=losses,net=len(wins)-len(losses),changed=changes,overrides=ops)
def collect(bank,presets,variant='original',tag=''):
    rows=lines(HERE/(bank+'-maps.jsonl'));arms=['parent',*[n+'-'+k for n in ('ordinary','family') for k in presets]];packed=[]
    for i,r in enumerate(rows):
        trips={}
        for n in arms:
            prefix='hard-' if bank=='pick' and variant=='hard' and n!='parent' else '';d=json.loads((HERE/(bank+'-'+prefix+n)/f'{i:03}.json').read_bytes());assert d['geometry']==r['geometry'] and d['index']==i and d['length']*2==len(d['actions']);trips[n]=d
        packed.append(dict(index=i,geometry=r['geometry'],tier=r['tier'],family=r['family'],trips=trips))
    file=HERE/(tag+('pick-routes.jsonl' if bank=='pick' else 'held-'+bank+'.jsonl'));file.write_text(''.join(json.dumps(z,separators=(',',':'))+'\n' for z in packed),encoding='utf8',newline='\n');base=[z['trips']['parent'] for z in packed]
    out={}
    for n in arms:
        dd=[z['trips'][n] for z in packed];out[n]=summary(dd,base);out[n]['tiers']={t:sum(q['outcome']=='SUCCESS' for q,z in zip(dd,packed) if z['tier']==t) for t in ('H1','H2','H3','H4')}
    save(HERE/(tag+bank+'-summary.json'),dict(rows=digest(file),arms=out));return out
def freeze():
    assert not(HERE/'freeze.json').exists();r=json.loads((HERE/'pick-rule.json').read_bytes());assert r['rule']==RULE;variant=json.loads((HERE/'development-choice.json').read_bytes())['variant'];out=collect('pick',list(PRESETS),variant)
    if variant=='hard':collect('pick',list(PRESETS),'original','initial-')
    def rank(k):
        d=[out[n+'-'+k] for n in ('ordinary','family')];return [sum(q['net'] for q in d),min(q['net'] for q in d),-sum(len(q['lost']) for q in d),-sum(len(q['changed']) for q in d)]
    names=RUNTIME+(('hard_model.py','hard-family.pt','hard-ordinary.pt') if variant=='hard' else ());key=max(PRESETS,key=rank);f=dict(variant=variant,development_choice=digest(HERE/'development-choice.json'),preset=key,preset_values=PRESETS[key],runtime={n:digest(HERE/n) for n in names},parent=digest(SUITE/'wave9/seal.json'),pick_rule=digest(HERE/'pick-rule.json'),pick=digest(HERE/'pick-summary.json'),fit=digest(HERE/'fit.json'),registered=digest(HERE/'registration.json'),rankings={k:rank(k) for k in PRESETS});save(HERE/'freeze.json',f)
    for arm in ('family','ordinary'):save(HERE/('selection.json' if arm=='family' else 'ordinary-selection.json'),dict(arm=arm,freeze=digest(HERE/'freeze.json')))
    print('frozen',key,digest(HERE/'freeze.json'),[(n,out[n]['success']) for n in ('parent','family-'+key,'ordinary-'+key)],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('what',choices=['register','freeze','first','second']);arg=p.parse_args().what
    if arg=='register':register()
    elif arg=='freeze':freeze()
    else:
        f=json.loads((HERE/'freeze.json').read_bytes());out=collect(arg,[f['preset']]);print(arg,[(k,v['success'],len(v['rescued']),len(v['lost'])) for k,v in out.items()],flush=True)
if __name__=='__main__':main()
