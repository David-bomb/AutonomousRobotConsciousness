"""Antithetic terminal gradient and equally budgeted random search in the same geometry panels."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import argparse,json,os,random,time
from es_banks import HERE,panel,put,sha
import es_policy as P
from es_drive import run_one
import numpy as np
SCALES=[.15,.45,1.05,2.20];SEEDS=[893353105,893353106];ZERO=[0.]*8;ARMS=('ES','RS')
def moments(split):return [json.loads((HERE/split/f'{i:03}.json').read_bytes()) for i in range(len(panel(split)))]
def path(row,n):return row['paths'][row['arms'][n]]
def wins(rows,n):return np.array([path(r,n)['terminal'][0]=='SUCCESS' for r in rows],bool)
def compact(rows,arm):
    w=wins(rows,'W9');v=wins(rows,arm);paths=[path(r,arm) for r in rows]
    return dict(success=int(v.sum()),rescues=int((v&~w).sum()),losses=int((w&~v).sum()),edits=sum(x['edits'] for x in paths),multi_cell=sum(x['distinct_edited_cells']>=2 for x in paths),multi_step=sum(x['edits']>=2 for x in paths),after_service=sum(x['edits_after_service'] for x in paths),steps=sum(x['terminal'][5] for x in paths))
def directions(seed,count):
    rng=random.Random(seed);return np.array([[rng.choice((-1.,1.)) for _ in range(8)] for i in range(count)])
def evaluate(pool,split,models):
    put(HERE/(split+'-configs.json'),models);rr=panel(split);start=time.monotonic()
    pending=[pool.submit(run_one,(split,i,r,models)) for i,r in enumerate(rr)]
    for k,f in enumerate(as_completed(pending),1):
        f.result()
        if k%12==0 or k==len(rr):print(split,k,'/',len(rr),round(time.monotonic()-start,1),flush=True)
def pilot(pool):
    z=np.asarray(P.INITIAL);ds=directions(893353104,4);models={'W9':ZERO,'initial':P.INITIAL}
    for i,s in enumerate(SCALES):
        for j,d in enumerate(ds):
            for k,sign in enumerate((1,-1)):models[f'p{i}-{j}-{k}']=(z+sign*s*d).tolist()
    evaluate(pool,'pilot',models);rows=moments('pilot');base=wins(rows,'initial').mean();g=[]
    for i,s in enumerate(SCALES):
        discord=[];reward=[];summaries={}
        for j in range(4):
            plus,minus=[f'p{i}-{j}-{k}' for k in (0,1)];p,m=wins(rows,plus),wins(rows,minus);discord.append(p!=m);reward.extend([p.mean(),m.mean()])
            for n in (plus,minus):summaries[n]=compact(rows,n)
        arr=np.stack(discord);avg=float(np.mean(reward))
        g.append(dict(radius=s,discordant=int(arr.sum()),geometries=int(arr.any(0).sum()),avg_success=avg,within_loss_bound=bool(avg>=base-.15),summary=summaries))
    qualified=[r for r in g if r['within_loss_bound'] and r['discordant']>=4 and r['geometries']>=2]
    eligible=[r for r in g if r['within_loss_bound']]
    selected=(qualified[0] if qualified else max(eligible,key=lambda r:r['discordant']) if eligible else max(g,key=lambda r:r['avg_success']))
    put(HERE/'pilot-result.json',dict(radius=selected['radius'],scales=g,W9=compact(rows,'W9'),initial=compact(rows,'initial')))
    return selected['radius']
def schedule(seed,roundno):return directions(seed,6*7).reshape(7,6,8)[roundno-1]
def round_models(centers,radius,roundno):
    configs={'W9':ZERO}
    for seed_idx,seed in enumerate(SEEDS):
        ds=schedule(seed,roundno)
        for algorithm in ARMS:
            tag=f'{algorithm}{seed_idx}';center=np.array(centers[tag]);configs[tag]=center.tolist()
            for j,direction in enumerate(ds):
                for k,sign in enumerate((1,-1)):configs[f'{tag}-{j}-{k}']=(center+sign*radius*direction).clip(-3,3).tolist()
    return configs
def update(centers,rows,models,radius,roundno):
    next_centers={};stats={}
    for si,seed in enumerate(SEEDS):
        ds=schedule(seed,roundno)
        for algorithm in ARMS:
            tag=f'{algorithm}{si}';center=np.asarray(centers[tag]);rewards=wins(rows,tag);options=[f'{tag}-{i}-{k}' for i in range(6) for k in range(2)]
            outcomes=np.stack([wins(rows,n) for n in options]).reshape(6,2,-1)
            diff=(outcomes[:,0].astype(float)-outcomes[:,1]).mean(1)
            if algorithm=='ES':
                grad=(diff[:,None]*ds).mean(0)/(np.sqrt(np.mean(diff**2))+.04);grad/=max(1.,np.sqrt(np.mean(grad**2)));new=center+.6*radius*grad;winner=None
            else:
                winner=max([tag]+options,key=lambda n:int(wins(rows,n).sum()));new=.4*center+.6*np.array(models[winner]) if winner!=tag else center
            next_centers[tag]=new.clip(-3,3).tolist()
            stats[tag]=dict(center_success=int(rewards.sum()),discordant=int((outcomes[:,0]!=outcomes[:,1]).sum()),differences=diff.tolist(),options={n:compact(rows,n) for n in options},center_summary=compact(rows,tag),random_winner=winner)
    return next_centers,stats
def learn(pool):
    assert (HERE/'preflight.json').is_file() and (HERE/'banks.json').is_file()
    radius=pilot(pool);centers={f'{alg}{i}':P.INITIAL for i in (0,1) for alg in ARMS};history=[]
    for roundno in range(1,8):
        if datetime.now(timezone.utc).strftime('%H:%M')>='15:28':break
        split=f'round-{roundno}';models=round_models(centers,radius,roundno);evaluate(pool,split,models)
        if datetime.now(timezone.utc).strftime('%H:%M')>='15:28':break
        centers,stats=update(centers,moments(split),models,radius,roundno)
        put(HERE/(split+'-updates.json'),dict(centers=centers,stats=stats,radius=radius,full_rides_per_program=13*24));history.append(centers)
    assert len(history)>=3
    candidates={'W9':ZERO,'initial':P.INITIAL}
    for alg in ARMS:
        finals=[np.mean([v[f'{alg}{i}'] for v in history[-3:]],axis=0) for i in (0,1)]
        for k,w in zip(('avg','s1','s2'),[np.mean(finals,axis=0),*finals]):candidates[f'{alg}-{k}']=w.tolist()
    put(HERE/'training-done.json',dict(rounds=len(history),radius=radius,candidates=candidates,per_program_rides=13*24*len(history),logical_rides_per_algorithm=2*13*24*len(history)))
def pick(pool):
    train=json.loads((HERE/'training-done.json').read_bytes());candidates=train['candidates'];evaluate(pool,'pick',candidates);rows=moments('pick')
    table={n:compact(rows,n) for n in candidates};selected={alg:max([f'{alg}-{k}' for k in ('avg','s1','s2')],key=lambda n:(table[n]['success'],-table[n]['losses'])) for alg in ARMS}
    models={'W9':ZERO,'initial':P.INITIAL,'primary':candidates[selected['ES']],'random':candidates[selected['RS']]}
    for n,theta in models.items():put(HERE/(n+'-weights.json'),{'theta':theta})
    put(HERE/'freeze.json',dict(primary=selected['ES'],random=selected['RS'],table=table,models=models,files={n:sha(HERE/n) for n in ['registration.md','banks.json','es_policy.py','public_distances.cpp','public_distances.dll','es_drive.py','es_search.py','preflight.json','training-done.json','pilot-result.json','primary-weights.json','random-weights.json','initial-weights.json','W9-weights.json','hold-1-maps.jsonl','hold-2-maps.jsonl','pick-maps.jsonl']},utc=datetime.now(timezone.utc).isoformat()))
def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['learn','pick','held']);p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        if a.stage=='learn':learn(pool)
        elif a.stage=='pick':pick(pool)
        else:
            fr=json.loads((HERE/'freeze.json').read_bytes());assert all(sha(HERE/n)==x for n,x in fr['files'].items())
            for s in ['hold-1','hold-2']:evaluate(pool,s,fr['models'])
if __name__=='__main__':main()
