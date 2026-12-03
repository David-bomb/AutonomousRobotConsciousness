"""Threshold selection receives only non-held outcomes. Evaluate final precomputed scores separately."""
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
HORIZONS=[1,8,16,24]
THRESHOLDS=[.001,.125,.25,.375,.5,.625,.75,1.,2.]
def read(name):return json.loads((P/name).read_bytes())
def write(name,o):(P/name).write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def features(z):
    a=np.array([t['tail'] for w in z['worlds'] for t in w['traces']],float).reshape(-1,2,4)
    if not len(a):return [[0.]*4,[0.]*4]
    return a.mean(0).tolist()
def load(split):
    real={r['id']:r for r in read(f'actual-{split}.json')};rows=[]
    for key in read('scale.json')['ids']:
        if key not in real:continue
        a=real[key];z=read('predictions/'+key+'.json');score=features(z)
        rows.append(dict(**a,actual=int(a['alternative']=='SUCCESS')-int(a['parent']=='SUCCESS'),signed=(np.array(score[1])-np.array(score[0])).tolist(),arms=score))
    return sorted(rows,key=lambda r:(r['index'],r['step']))
def chosen(rows,k,t):
    prior=set();out=[]
    for r in rows:
        if r['index'] not in prior and r['signed'][k]>=t:
            out.append(r);prior.add(r['index'])
    return out
def metric(rows):
    gain=[r['id'] for r in rows if r['actual']==1];loss=[r['id'] for r in rows if r['actual']==-1]
    return dict(interventions=len(rows),gains=len(gain),losses=len(loss),net=len(gain)-len(loss),gain_ids=gain,loss_ids=loss)
def fit():
    rows=load('train');dest=P/'rule.json';rules=[]
    for k,h in enumerate(HORIZONS):
        choices=[]
        for t in THRESHOLDS:
            stats=metric(chosen(rows,k,t));choices.append((stats['net'],-stats['interventions'],t,stats))
        _,_,t,stats=max(choices,key=lambda z:z[:3]);rules.append(dict(h=h,threshold=t,training=stats))
    frozen=dict(rows=len(rows),geometries=len({r['index'] for r in rows}),plan=hashlib.sha256((P/'protocol.json').read_bytes()).hexdigest(),rules=rules)
    if dest.exists():assert read('rule.json')==frozen
    else:write('rule.json',frozen)
    print([(r['h'],r['threshold'],r['training']['net']) for r in rules])
def auc(positive,negative):
    if not len(positive) or not len(negative):return None
    comparison=np.asarray(positive)[:,None]-np.asarray(negative)[None,:]
    return float((np.count_nonzero(comparison>0)+.5*np.count_nonzero(comparison==0))/comparison.size)
def summarize(rows,rules):
    totals=Counter(r['actual'] for r in rows)
    out=[];selected=[]
    for k,rule in enumerate(rules):
        t=rule['threshold'];sel=chosen(rows,k,t);selected.append(sel)
        pos=lambda cond:[r['signed'][k] for r in rows if cond(r['actual'])]
        win=pos(lambda d:d>0);loss=pos(lambda d:d<0);ties=pos(lambda d:d==0)
        ms=metric(sel);allms=metric([r for r in rows if r['signed'][k]>=t])
        out.append(dict(h=rule['h'],threshold=t,map_paired=ms,all_interventions=allms,
                        gain_vs_loss_auc=auc(win,loss),gain_vs_rest_auc=auc(win,loss+ties),
                        avoid_loss_vs_rest_auc=auc(win+ties,loss),mean_by_actual=[np.mean(v).item() if len(v) else None for v in (loss,ties,win)],
                        raw_acceptances={str(t):metric(chosen(rows,k,t)) for t in THRESHOLDS}))
    groups=sorted({r['index'] for r in rows});d=[]
    for group in groups:
        value=lambda sel:sum(r['actual'] for r in sel if r['index']==group)
        d.append(value(selected[-1])-value(selected[0]))
    rng=np.random.default_rng(893344099)
    ci=np.quantile(np.asarray(d)[rng.integers(len(d),size=(10000,len(d)))].sum(1),[.025,.975]).tolist()
    diff=sum(d);return dict(rows=len(rows),geometries=len(groups),true_gains=totals[1],true_losses=totals[-1],ties=totals[0],always_first=metric(chosen(rows,0,-2.)),
                            by_horizon=out,difference_24_vs_1=diff,bootstrap_net_difference_percentile95=ci,
                            prospective=bool(out[-1]['map_paired']['net']>0 and diff>=1))
def assess():
    frozen=read('rule.json');rows=load('held');train=load('train')
    write('causal-assessment.json',dict(rule_sha=hashlib.sha256((P/'rule.json').read_bytes()).hexdigest(),
          held=summarize(rows,frozen['rules']),sensitivity_without_0=summarize([r for r in rows if r['index']!=0],frozen['rules']),train=summarize(train,frozen['rules'])))
    write('held-paired.json',rows);write('train-paired.json',train)
    res=read('causal-assessment.json')['held'];print(res['rows'],res['geometries'],res['true_gains'],res['true_losses'],[(r['h'],r['threshold'],r['map_paired']['gains'],r['map_paired']['losses'],r['gain_vs_loss_auc']) for r in res['by_horizon']],res['prospective'])
    source=P.parents[1]/'diplom-rl90/survey/capacity-causal-data'
    seen=[json.loads((source/f'{i:05}.json').read_bytes())['parent'] for i in range(0,1600,7)]
    base=seen.count('SUCCESS')
    write('reconstructed-held-starts.json',dict(geometries=len(seen),wave9=base,had_candidates=res['geometries'],
          always_first=base+res['always_first']['net'],frozen={r['h']:base+r['map_paired']['net'] for r in res['by_horizon']},
          design='Original W9 on every held geometry, switch exactly once at earliest threshold-passing recorded intervention and follow its recorded W9 suffix.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['fit','assess']);a=p.parse_args();(fit if a.mode=='fit' else assess)()
