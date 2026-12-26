"""Recalculate optimizer updates, paired outcomes and the contribution of later actions."""
from collections import Counter
from hashlib import sha256
from math import comb
import json,sys
from es_banks import HERE,panel,put,sha
from es_search import SEEDS,SCALES,ARMS,compact,moments,path
import numpy as np
def obj(n):return json.loads((HERE/n).read_bytes())
def compare(rows,a,b):
    gain=[];loss=[];both=neither=0
    for r in rows:
        aa=path(r,a);bb=path(r,b);u=aa['terminal'][0]=='SUCCESS';v=bb['terminal'][0]=='SUCCESS'
        if u==v:
            both+=u;neither+=not u
        else:
            (gain if v else loss).append(dict(geometry=r['geometry'],tier=r['tier'],before=aa['terminal'],after=bb['terminal'],after_edits=bb['edits'],after_distinct_edited_cells=bb['distinct_edited_cells'],first_different_action=next(i for i,(x,y) in enumerate(zip(bytes.fromhex(aa['actions']),bytes.fromhex(bb['actions']))) if x!=y)))
    discord=len(gain)+len(loss);p=min(1.,2*sum(comb(discord,k) for k in range(min(len(gain),len(loss))+1))/2**discord) if discord else 1.
    return dict(gains=len(gain),losses=len(loss),both_succeeded=both,both_failed=neither,net=len(gain)-len(loss),discordant_exact_p=p,gain_rows=gain,loss_rows=loss)
def metric(rows,arm):
    paths=[path(r,arm) for r in rows];ends=[p['terminal'] for p in paths];outcomes=Counter(t[0] for t in ends)
    return compact(rows,arm)|dict(outcomes=outcomes,refuels=sum(t[6] for t in ends),repairs=sum(t[7] for t in ends),fuel_spent=sum(t[5] for t in ends),health_wear=sum(t[5]//2 for t in ends),end_fuel_sum=sum(t[3] for t in ends),end_health_sum=sum(t[4] for t in ends),success_by_tier={t:sum(path(r,arm)['terminal'][0]=='SUCCESS' for r in rows if r['tier']==t) for t in ['H1','H2','H3','H4']})
def optimizer():
    from random import Random
    d=obj('training-done.json');p=obj('pilot-result.json');radius=d['radius'];initial=np.asarray(obj('pilot-configs.json')['initial']);hist=[];centers={f'{a}{i}':initial for i in range(2) for a in ARMS}
    directions={};allcounts=Counter();rounds=[];largest_flat_failure=None
    for i,seed in enumerate(SEEDS):
        rng=Random(seed);directions[i]=[[np.array([rng.choice((-1.,1.)) for _ in range(8)]) for j in range(6)] for z in range(7)]
    for k in range(1,d['rounds']+1):
        s=f'round-{k}';raw=moments(s);cfg=obj(s+'-configs.json');update=obj(s+'-updates.json');record={};gradients={}
        for i in range(2):
            for alg in ARMS:
                n=f'{alg}{i}';c=centers[n];np.testing.assert_allclose(c,cfg[n],rtol=0,atol=2e-15)
                diff=[];pluswins=minuswins=0;maps=set();multichoice=0;direction_pairs=[]
                for j,t in enumerate(directions[i][k-1]):
                    names=[f'{n}-{j}-0',f'{n}-{j}-1']
                    for b,name in enumerate(names):np.testing.assert_allclose(np.clip(c+(1-2*b)*radius*t,-3,3),cfg[name],rtol=0,atol=2e-15)
                    up=down=0
                    for r in raw:
                        a,b=[path(r,name) for name in names];wa=a['terminal'][0]=='SUCCESS';wb=b['terminal'][0]=='SUCCESS';up+=wa and not wb;down+=wb and not wa
                        if wa!=wb:maps.add(r['geometry']);multichoice+=max(a['distinct_edited_cells'],b['distinct_edited_cells'])>=2
                    pluswins+=up;minuswins+=down;diff.append((up-down)/len(raw));direction_pairs.append([up,down])
                D=np.asarray(directions[i][k-1]);delta=np.asarray(diff)
                grad=np.sum(delta[:,None]*D,axis=0)/6/(float(np.sqrt(sum(x*x for x in diff)/6))+.04);grad=grad/max(1.,float(np.sqrt(sum(x*x for x in grad)/8)))
                gradients[n]=grad
                if alg=='ES':new=c+.6*radius*grad
                else:
                    opts=[n]+[f'{n}-{j}-{b}' for j in range(6) for b in range(2)]
                    counts=[sum(path(r,arm)['terminal'][0]=='SUCCESS' for r in raw) for arm in opts];winner=opts[counts.index(max(counts))];new=c+.6*(np.asarray(cfg[winner])-c)
                centers[n]=np.clip(new,-3,3);np.testing.assert_allclose(centers[n],update['centers'][n],rtol=0,atol=2e-15)
                record[n]=dict(plus_only=pluswins,minus_only=minuswins,distinct_discordant_maps=len(maps),discordant_with_repeated_cell_edits=multichoice,pairs=direction_pairs,mean_terminal_difference=float(delta.mean()),center=compact(raw,n),update_rms=float(np.sqrt(np.mean((centers[n]-c)**2))))
        g,h=gradients['ES0'],gradients['ES1'];den=float(np.linalg.norm(g)*np.linalg.norm(h));cos=float(g@h/den) if den else None
        counts=Counter()
        for row in raw:
            counts.update(row['counts']);counts['distinct_full_action_tapes']+=len(row['paths'])
            yields={x['terminal'][0]=='SUCCESS' for x in row['paths']}
            label='mixed_terminals' if len(yields)>1 else 'all_entered_B' if True in yields else 'none_entered_B'
            counts[label+'_maps']+=1
            if label=='none_entered_B' and (largest_flat_failure is None or row['counts']['logical_moves']>largest_flat_failure['logical_moves']):
                largest_flat_failure=dict(round=k,geometry=row['geometry'],tier=row['tier'],logical_moves=row['counts']['logical_moves'],distinct_tapes=len(row['paths']),terminal_causes=sorted({x['terminal'][0] for x in row['paths']}))
        budget={}
        for alg in ARMS:
            sub=[n for n in cfg if n.startswith(alg)];budget[alg]=dict(logical_full_rides=len(sub)*len(raw),distinct_parameter_geometry_pairs=len({tuple(cfg[n]) for n in sub})*len(raw),logical_native_actions=sum(path(r,n)['terminal'][5] for r in raw for n in sub))
        allcounts.update(counts);rounds.append(dict(round=k,arms=record,ES_gradient_cosine=cos,physical=counts,budget=budget));hist.append({key:val.copy() for key,val in centers.items()})
    for alg in ARMS:
        w=[np.mean([v[f'{alg}{i}'] for v in hist[-3:]],0) for i in range(2)]
        for n,v in zip(('avg','s1','s2'),[np.mean(w,0),*w]):np.testing.assert_allclose(v,d['candidates'][f'{alg}-{n}'],atol=2e-15,rtol=0)
    summaries={};rows=moments('pilot');base_count=sum(path(r,'initial')['terminal'][0]=='SUCCESS' for r in rows);reconstructed=[]
    for i,radius_here in enumerate(SCALES):
        cs=[compact(rows,f'p{i}-{j}-{b}') for j in range(4) for b in range(2)]
        disagree=[(k,j) for k,r in enumerate(rows) for j in range(4) if (path(r,f'p{i}-{j}-0')['terminal'][0]=='SUCCESS')!=(path(r,f'p{i}-{j}-1')['terminal'][0]=='SUCCESS')]
        avg=sum(x['success'] for x in cs)/(8*len(rows));n=len(disagree);nm=len({m for m,j in disagree})
        assert n==p['scales'][i]['discordant'] and nm==p['scales'][i]['geometries'] and abs(avg-p['scales'][i]['avg_success'])<1e-14
        reconstructed.append((radius_here,n,nm,avg,avg>=base_count/len(rows)-.15))
        summaries[str(radius_here)]=dict(discordant=p['scales'][i]['discordant'],distinct_discordant_maps=p['scales'][i]['geometries'],rescues=sum(x['rescues'] for x in cs),losses=sum(x['losses'] for x in cs),multiple_cells=sum(x['multi_cell'] for x in cs),rides=len(rows)*len(cs),mean_success=p['scales'][i]['avg_success'])
    eligible=[x for x in reconstructed if x[4]];qualified=[x for x in eligible if x[1]>=4 and x[2]>=2]
    chosen=qualified[0] if qualified else max(eligible,key=lambda x:x[1]) if eligible else max(reconstructed,key=lambda x:x[3])
    assert chosen[0]==radius
    put(HERE/'optimizer-audit.json',dict(rounds=rounds,training=allcounts,largest_flat_failure=largest_flat_failure,scale=summaries,logical_per_algorithm=d['logical_rides_per_algorithm'],overall_W9_reference_rides=len(rounds)*24,pilot_shared_reference_rides=2*24,independent_update_tolerance=2e-15,all_proposals_and_final_vectors_verified=True))
def held():
    splits={s:moments(s) for s in ['hold-1','hold-2']};splits['both']=splits['hold-1']+splits['hold-2'];checks=Counter()
    for s,rr in splits.items():
        metrics={n:metric(rr,n) for n in ['W9','initial','primary','random']};pairs={a+' -> '+b:compare(rr,a,b) for a,b in [('W9','initial'),('W9','primary'),('W9','random'),('initial','primary'),('random','primary')]}
        counts=Counter()
        for i,r in enumerate(rr):
            counts.update(r['counts'])
            if s=='both':continue
            repeat=obj(f'{s}-repeat/{i:03}.json');assert repeat['geometry']==r['geometry']
            for a,c in repeat['arms'].items():
                expected=path(r,a);assert c['terminal']==expected['terminal'] and c['actions_sha256']==sha256(bytes.fromhex(expected['actions'])).hexdigest()
                checks['cold_episodes']+=1;checks['cold_native_steps']+=c['terminal'][5];checks['byte_exact_W9_scores']+=c['stock_score_byte_checks'];checks['public_6_field_arrays_verified']+=c['public_route_arrays_verified']
        put(HERE/(s+'-physical.json'),dict(maps=len(rr),arms=metrics,pairs=pairs,group_counts=counts))
    put(HERE/'official-repeat.json',dict(counts=checks,all_action_and_endpoint_mismatches=0))
def secondary():
    rr=[json.loads(f.read_bytes()) for f in sorted((HERE/'multiple-decisions').glob('*.json'))];assert len(rr)==192
    methods=['W9','full','first-only','skip-first'];tot={a:Counter(r['arms'][a]['terminal'][0] for r in rr) for a in methods};pairs={}
    for a,b in [('W9','full'),('W9','first-only'),('first-only','full'),('skip-first','full')]:
        delta=[]
        for r in rr:
            aa,bb=r['arms'][a],r['arms'][b];wa=aa['terminal'][0]=='SUCCESS';wb=bb['terminal'][0]=='SUCCESS'
            if wa!=wb:delta.append(dict(geometry=r['geometry'],tier=r['tier'],gain=int(wb)-int(wa),a_terminal=aa['terminal'],b_terminal=bb['terminal'],full_changes=r['arms']['full']['applied_changes']))
        pairs[a+' -> '+b]=dict(gains=sum(x['gain']>0 for x in delta),losses=sum(x['gain']<0 for x in delta),examples=delta)
    put(HERE/'multiple-decision-results.json',dict(n=len(rr),outcomes=tot,pairs=pairs,full_repeated_disagreements=sum(r['arms']['full']['applied_changes']>=2 for r in rr)))
def first_differences():
    from es_drive import Board,Environment,level,reset
    import es_policy as P
    theta=np.array(obj('primary-weights.json')['theta']);cases=[]
    features=['urgent_fuel','urgent_repair','weighted_optimistic_service','weighted_confirmed_service','optimistic_goal','confirmed_goal','frontier','last_direction']
    def physical(board,tape):
        st=board.origin();first={};minfuel=st[1];minhealth=st[2];transitions=[];previous=None
        for t,a in enumerate(tape):
            st,service,status=board.go(st,a);minfuel=min(minfuel,st[1]);minhealth=min(minhealth,st[2])
            if service:
                event=dict(type=service,step=t+1,position=board.pos(st[0]),fuel=st[1],health=st[2])
                first.setdefault(service,event)
                if previous!=service and len(transitions)<6:transitions.append(event)
                previous=service
        return dict(first=first,first_type_changes=transitions,min_fuel=minfuel,min_health=minhealth)
    for split in ('hold-1','hold-2'):
        for r,raw in zip(panel(split),moments(split),strict=True):
            a,b=path(raw,'W9'),path(raw,'primary');w=a['terminal'][0]=='SUCCESS';v=b['terminal'][0]=='SUCCESS'
            if w==v:continue
            reset();board=Board(r);e=Environment(level(r),health_period=2);h=(None,None);pa,pb=[bytes.fromhex(x['actions']) for x in (a,b)]
            t=next(k for k,(n,m) in enumerate(zip(pa,pb)) if n!=m)
            for n in pa[:t]:
                view=e.view;h=(view.fuel_distance,view.repair_distance);e.step(P.MOVES[n])
            view=e.view;q,phi=P.features(view,h);n,m=pa[t],pb[t];z=P.scored(view,h,theta)
            assert n==q.argmax() and m==z.argmax() and phi is not None
            delta=(phi[m]-phi[n])*theta
            assert abs(float(z[m]-z[n])-(float(q[m])-float(q[n])+float(delta.sum())))<3e-6
            cases.append(dict(split=split,geometry=r['geometry'],tier=r['tier'],gain=1 if v else -1,step=t,position=view.position,window=view.window,fuel=view.fuel,health=view.health,readings=[view.fuel_distance,view.repair_distance],prior_readings=h,stock_action=P.MOVES[n].name,primary_action=P.MOVES[m].name,stock_score_margin=float(q[n])-float(q[m]),corrected_primary_margin=float(z[m]-z[n]),terms={f:float(i) for f,i in zip(features,delta)},W9=physical(board,pa),primary=physical(board,pb),W9_terminal=a['terminal'],primary_terminal=b['terminal']))
    put(HERE/'held-first-differences.json',dict(coverage='every primary/W9 discordant held terminal, first divergent observation on shared physical prefix',cases=cases))
def selection():
    rows=moments('pick');fr=obj('freeze.json');models=obj('training-done.json')['candidates'];result={}
    for k,v in models.items():
        success=losses=0
        for r in rows:
            own=path(r,k)['terminal'][0]=='SUCCESS';baseline=path(r,'W9')['terminal'][0]=='SUCCESS'
            success+=own;losses+=baseline and not own
        assert success==fr['table'][k]['success'] and losses==fr['table'][k]['losses'];result[k]=dict(success=success,losses=losses)
    for alg,target in [('ES','primary'),('RS','random')]:
        candidates=[f'{alg}-{s}' for s in ('avg','s1','s2')];order=sorted(candidates,key=lambda n:(-result[n]['success'],result[n]['losses'],candidates.index(n)))
        assert fr[target]==order[0] and obj(target+'-weights.json')['theta']==models[order[0]]
    assert all(sha(HERE/n)==h for n,h in fr['files'].items())
    put(HERE/'selection-audit.json',dict(pick=result,independent_selection=dict(primary=fr['primary'],random=fr['random']),all_immutable_files_checked=True))
if __name__=='__main__':{'optimizer':optimizer,'held':held,'secondary':secondary,'differences':first_differences,'selection':selection}[sys.argv[1]]()
