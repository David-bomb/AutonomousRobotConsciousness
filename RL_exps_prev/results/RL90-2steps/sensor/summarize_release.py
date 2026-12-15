"""Сводка терминальных и ранних физических исходов с парным dev-контролем."""
import argparse,json,hashlib,os
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('DIPLOM_ROOT','C:/Users/David/University/Diplom'))

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',nargs='+',required=True);p.add_argument('--selected',required=True);p.add_argument('--model',required=True);a=p.parse_args();
    baseline={r['id']:r for f in (ROOT/'results/RL-2steps/evaluation/conservative-original-p2/dev').glob('*.json') if (r:=json.loads(f.read_bytes()))};assert len(baseline)==100
    runs={};training={};bank_names=['samples1','samples2','causal1','select1','terminal1'];groups={}
    for name in bank_names:
        b=json.loads((HERE/name/'bank.json').read_bytes());groups[name]={g for _,g in b['maps']}
    for name in ['select1','hybrid1','hybrid2','terminal1','council_prefix','council_terminal','mission_prefix','all_prefix','all_prefix_legal','all_terminal_base','all_terminal_legal']:
        f=HERE/name/'summary.json'
        if f.exists():training[name]=json.loads(f.read_bytes())
    for name in a.runs:
        folder=HERE/name; bank=json.loads((folder/'bank.json').read_bytes()); regs=bank['ids'];items=[json.loads(f.read_bytes()) for f in sorted(folder.glob('*.json')) if f.stem not in ['summary','bank']];assert len(items)==100
        for j,key in enumerate(regs):
            episodes=[(r,t) for r in items for t in [r['trips'][j]]];states=Counter(t['status'] for _,t in episodes);paired={z:[] for z in ['rescued','regressed']};
            for r,t in episodes:
                old=baseline[r['name']];assert old['geometry']==r['geometry'];v=t['status']=='SUCCESS';b=old['outcome']=='SUCCESS'
                if v!=b:paired['rescued' if v else 'regressed'].append(r['name'])
            runs[f'{name}/{key}']=dict(outcomes=states,early_or_win=sum(t['status']=='SUCCESS' or t['switch'] is not None for _,t in episodes),handoff=sum(t['switch'] is not None for _,t in episodes),both_services=sum(t['both'] for _,t in episodes),first_f=sum(t['first_f'] for _,t in episodes),first_r=sum(t['first_r'] for _,t in episodes),by_tier={f'H{k}':sum(t['status']=='SUCCESS' and r['tier']==f'H{k}' for r,t in episodes) for k in range(1,5)},**paired)
    u=groups['samples1']|groups['samples2']|groups['causal1'];assert not(u&groups['select1'] or u&groups['terminal1'] or groups['terminal1']&groups['select1'])
    doc=dict(selected=a.selected,weights=digest(HERE/a.model),unique_new_training_geometries=len(u),train_trajectory_counts={n:len(g) for n,g in groups.items()},early_training=json.loads((HERE/'round2.json').read_bytes())['states'],paired_training={k:v for k,v in json.loads((HERE/'council800.json').read_bytes()).items() if k in ['geometry_count','states','paired_outcome_disagreements','unrecoverable_alternatives','physical_alternatives']},own_early_control=json.loads((HERE/'dev1/summary.json').read_bytes()),historical_dev=dict(success=sum(r['outcome']=='SUCCESS' for r in baseline.values()),both=sum(bool(r['refuels'] and r['repairs']) for r in baseline.values())),full_dev=runs,training_trials=training)
    if (HERE/'causal_all').exists():
        import numpy as np
        totals=Counter()
        for name,geometry in json.loads((HERE/'causal_all/bank.json').read_bytes())['maps']:
            with np.load(HERE/'causal_all'/(name+'.npz')) as full, np.load(HERE/'causal1'/(name+'.npz')) as original:
                assert str(full['geometry'])==str(original['geometry'])==geometry
                if 'rewards' not in full:continue
                a=original['rewards'][:,:,0];b=full['rewards'][:,:,0];legal=full['legal']
                assert np.array_equal(a[a>=0],b[a>=0]) and (b[legal]>=0).all()
                totals['all_physical_alternatives']+=int(legal.sum())
                totals['original_legal_alternatives']+=int(((a>=0)&legal).sum())
                totals['all_physical_attempts']+=int((b>=0).sum())
                totals['additional_continuations']+=int(((a<0)&legal).sum())
                totals['preserved_wall_attempts']+=int(((b>=0)&~legal).sum())
                totals['newly_salvageable_states']+=int((~((a>0)&legal).any(1)&((b>0)&legal).any(1)).sum())
                totals['different_outcomes_within_state']+=int((((b>0)&legal).any(1)&((b==0)&legal).any(1)).sum())
        doc['exhaustive_comparisons']=totals
    base=HERE/'all_terminal_base';new=HERE/'all_terminal_legal'
    if (new/'summary.json').exists():
        paired={'rescued':[],'regressed':[]};table=Counter()
        for n,g in json.loads((base/'bank.json').read_bytes())['maps']:
            history=json.loads((base/(n+'.json')).read_bytes());candidate=json.loads((new/(n+'.json')).read_bytes())
            assert history['geometry']==candidate['geometry']==g
            original=history['trips'][0];learned=candidate['trips'][0]
            old=original['status']=='SUCCESS';now=learned['status']=='SUCCESS'
            table['original_success']+=int(old);table['learned_success']+=int(now)
            table['original_both']+=int(original['both']);table['learned_both']+=int(learned['both'])
            if old!=now:paired['rescued' if now else 'regressed'].append(n)
        doc['fresh_terminal_comparison']=dict(**table,**paired)
    (HERE/'result.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(runs,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
