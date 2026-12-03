"""Evaluate nested Monte Carlo widths on the same measured branches without changing the release rule."""
import argparse,hashlib,json,time
from collections import Counter
import numpy as np
from core import HERE,draw,rollout,unpack,save
import analysis as A
def selected():
    cases=A.read('public.json');held=[c for c in cases if c['split']=='held']
    train=sorted((c for c in cases if c['split']=='train'),key=lambda c:hashlib.sha256(f'world-count{c["geometry"]}:{c["branch"]}'.encode()).hexdigest())[:160]
    return train+held
def run(offset,stride):
    folder=HERE/'world-count';folder.mkdir(exist_ok=True)
    for i,c in enumerate(selected()[offset::stride]):
        k=c['id'];dst=folder/(k+'.json')
        if dst.exists():continue
        primary=A.read('predictions/'+k+'.json');v,pair=unpack(c['obs'])
        prefix,_,_=draw(v,pair,8)
        z=rollout(v,pair,c['own'],c['alternative'],8,skip=len(primary['worlds']))
        assert z['stats'][2]==len(primary['worlds'])+len(z['worlds'])
        assert [(hashlib.sha256(flat).hexdigest(),style) for flat,style in prefix]==[(a['geometry'],a['style']) for a in primary['worlds']+z['worlds']]
        save(dst,dict(id=k,own=c['own'],alternative=c['alternative'],**z))
        if not i%16:print(k,i,flush=True)
def report():
    selected_ids={c['id'] for c in selected()};rules=A.read('rule.json')['rules'];sets={}
    for split in ('train','held'):
        base=[r for r in A.load(split) if r['id'] in selected_ids];out={};reference={};previous={}
        for width in (2,4,8):
            score=[];counts=Counter();diff=[];disagreement=Counter()
            for r in base:
                key=r['id'];old=A.read('predictions/'+key+'.json');new=A.read('world-count/'+key+'.json')
                ww=(old['worlds']+new['worlds'])[:width];counts[len(ww)]+=1
                vv=np.array(A.features({'worlds':ww}));signed=(vv[1]-vv[0]).tolist()
                if ww:
                    within=np.array([[w['traces'][j+1]['tail'][3]-w['traces'][j]['tail'][3] for j in (0,2)] for w in ww])
                    world_means=within.mean(1)
                    disagreement['same_world_phases_different']+=int(np.any(within[:,0]!=within[:,1]))
                    disagreement['different_world_means']+=int(np.ptp(world_means)>0)
                    disagreement['some_worlds_prefer_opposite_actions']+=int(world_means.min()<0<world_means.max())
                if width==2:assert signed==r['signed'];reference[key]=signed
                score.append(dict(r,signed=signed))
                diff.append((np.array(signed)-np.array(reference[key])).tolist())
            summaries=[]
            for k in (0,3):
                pos=[r['signed'][k] for r in score if r['actual']==1];neg=[r['signed'][k] for r in score if r['actual']==-1]
                cut=.5
                chosen_now={r['id'] for r in score if r['signed'][k]>=cut}
                chosen_two={r['id'] for r in score if reference[r['id']][k]>=cut}
                chosen_prev={r['id'] for r in score if previous.get(r['id'],reference[r['id']])[k]>=cut}
                summaries.append(dict(h=A.HORIZONS[k],gain_vs_loss_auc=A.auc(pos,neg),paired=A.metric(A.chosen(score,k,rules[k]['threshold'])),paired_at_half=A.metric(A.chosen(score,k,cut)),
                    accepted_at_half=len(chosen_now),decision_changes_at_half_vs_two=sorted(chosen_now^chosen_two),decision_changes_at_half_vs_previous_width=sorted(chosen_now^chosen_prev),
                    changed_sign_vs_two=int(sum(np.sign(r['signed'][k])!=np.sign(reference[r['id']][k]) for r in score)),mean_absolute_change=float(np.mean(np.abs(np.array(diff)[:,k])))))
            out[width]=dict(actual_world_count=counts,horizons=summaries,ordinary_H24_disagreement=disagreement)
            previous={r['id']:r['signed'] for r in score}
        sets[split]=out
    save(HERE/'world-count-assessment.json',sets);print('world-count results',[(k,[(h['h'],h['gain_vs_loss_auc'],h['paired']['net']) for h in v['horizons']]) for k,v in sets['held'].items()])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('run','report'));p.add_argument('--offset',type=int,default=0);p.add_argument('--stride',type=int,default=1);a=p.parse_args();run(a.offset,a.stride) if a.mode=='run' else report()
