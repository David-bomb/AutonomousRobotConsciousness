"""Map-paired actual finishes for immutable rules; validate the registered physical gate."""
import argparse,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from banks import P,sha,write
MODES=('wave9','old','strict-static4','strict-H1','joint-H24','raw-H24','strict-both-H24','pure-strict-H24','pure-raw-H24')
def read(f):return json.loads(f.read_bytes())
def load(folder):return [read(f) for f in sorted((P/folder).glob('*.json'))]
def actual(r):return int(r['changed']=='SUCCESS')-int(r['parent']=='SUCCESS')
def accepted(r,mode,width):return r['prediction']['actions'][str(width)][mode]==r['prediction']['alternative']
def select(rows,mode,width=4):
    groups=defaultdict(list)
    for row in rows:groups[row['geometry']].append(row)
    out={}
    for g,rr in groups.items():
        x=next((r for r in sorted(rr,key=lambda c:(c['step'],c['id'])) if accepted(r,mode,width)),None)
        if x is not None:out[g]=x
    return out
def stats(rows):
    gains=[r['id'] for r in rows if actual(r)>0];losses=[r['id'] for r in rows if actual(r)<0]
    return dict(selected=len(rows),gains=len(gains),losses=len(losses),net=len(gains)-len(losses),gain_ids=gains,loss_ids=losses)
def auc(rows,mode,ix):
    good=[r['prediction']['scores']['4'][mode][ix] for r in rows if actual(r)>0]
    bad=[r['prediction']['scores']['4'][mode][ix] for r in rows if actual(r)<0]
    if not good or not bad:return None
    d=np.asarray(good)[:,None]-np.asarray(bad);return float(np.mean((d>0)+.5*(d==0)))
def diff(rows,a,b,width=4):
    g=sorted({r['geometry'] for r in rows});aa=select(rows,a,width);bb=select(rows,b,width);vals=[];gains=[];losses=[]
    for geo in g:
        x=actual(aa[geo]) if geo in aa else 0;y=actual(bb[geo]) if geo in bb else 0
        delta=x-y;assert abs(delta)<=1
        vals.append(delta)
        if delta>0:gains.append(geo)
        if delta<0:losses.append(geo)
    rng=np.random.default_rng(893350000);bounds=np.quantile(np.asarray(vals)[rng.integers(len(vals),size=(3000,len(vals)))].sum(1),[.025,.975]).tolist() if vals else []
    return dict(switched=sum(accepted(r,a,width)!=accepted(r,b,width) for r in rows),net=sum(vals),gains=gains,losses=losses,cluster_percentile95=bounds)
def analyze(rows):
    domain=Counter()
    for r in rows:
        z=r['prediction'];domain.update(total_drawn=z['total'],all_strict=z['supported'],all_recognized_phases=z['total_matched_phases'],
              supported=int(z['supported']>0),at_least_four=int(z['supported']>=4),raw_sum=len(z['raw']),strict_sum=len(z['strict']),
              phase_single=sum(len(z['worlds'][k]['phases'])==1 for k in z['strict']),phase_double=sum(len(z['worlds'][k]['phases'])==2 for k in z['strict']))
    modes={m:dict(interventions=stats([r for r in rows if accepted(r,m,4)]),maps=stats(select(rows,m).values())) for m in MODES}
    modes2={m:stats(select(rows,m,2).values()) for m in MODES}
    comparisons={m:diff(rows,'joint-H24',m) for m in ('wave9','old','strict-H1','raw-H24','strict-both-H24')}
    effects=[]
    for r in rows:
        z=r['prediction'];ds=z['actions']['4']
        if len({ds[m] for m in ('old','strict-H1','joint-H24','raw-H24','strict-both-H24')})==1:continue
        effects.append(dict(id=r['id'],geometry=r['geometry'],delta=actual(r),step=r['step'],strict=z['supported'],phases=[z['worlds'][k]['phases'] for k in z['strict']],scores=z['scores']['4'],actions=ds))
    return dict(rows=len(rows),geometries=len({r['geometry'] for r in rows}),actual=stats(rows),coverage=domain,modes=modes,two_world_maps=modes2,
                width_changes={m:sum(accepted(r,m,2)!=accepted(r,m,4) for r in rows) for m in MODES},joint_vs=comparisons,
                auc={m:{str(h):auc(rows,m,k) for k,h in ((0,1),(2,24))} for m in ('raw','strict','strict-both')},discordant=effects)
def historical():
    rows=load('historical');assert len(rows)==129
    all_data=analyze(rows);old=all_data['modes']['old']['interventions'];assert (old['gains'],old['losses'],old['selected'])==(12,3,42)
    split=lambda g:int(hashlib.sha256(('joint-group'+g).encode()).hexdigest(),16)%4
    doc=dict(all=all_data,group0=analyze([r for r in rows if split(r['geometry'])==0]),groups123=analyze([r for r in rows if split(r['geometry'])!=0]))
    write(P/'historical-results.json',doc)
    specific=load('supplement')
    if len(specific)==6:write(P/'supplement-results.json',analyze(specific))
    print('historical',len(rows),{m:(e['maps']['gains'],e['maps']['losses']) for m,e in all_data['modes'].items()},flush=True)
def new():
    files=list((P/'new-trips').glob('*.json'));assert len(files)==2000
    n=sum(len(read(f)['branches']) for f in files);rows=load('new-scores');assert len(rows)==n
    bundles={'all':analyze(rows),'development':analyze([r for r in rows if r['batch']<10]),'holdout':analyze([r for r in rows if r['batch']>=10])}
    write(P/'new-results.json',dict(scanned=2000,events=n,**bundles));hist=read(P/'historical-results.json')['all'];supp=read(P/'supplement-results.json')
    total_change=sum(z['joint_vs']['old']['switched']+z['joint_vs']['strict-H1']['switched'] for z in (hist,supp,bundles['all']))
    hist_net=hist['modes']['joint-H24']['maps']['net'];new_net=bundles['all']['modes']['joint-H24']['maps']['net'];held_net=bundles['holdout']['modes']['joint-H24']['maps']['net']
    gate=dict(historical=hist_net,replication=new_net,heldout=held_net,distinct_action_comparisons=total_change,
              prospective=(max(hist_net,new_net)>=2 and held_net>=0 and total_change>0),plan_sha=sha(P/'protocol.json'))
    write(P/'physical-gate.json',gate);print('new',n,gate,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('historical','new'));a=p.parse_args();(historical if a.mode=='historical' else new)()
