"""Separate whole-trip coverage, true-frame checks, eligibility and two valid tail lower bounds."""
import collections
from base import *
from independent import fields
from frontier import query,rank
from proof import Physical,bfs
def main():
    raw=(P/'train-1600.jsonl').read_bytes().splitlines()
    true=[read(f) for f in sorted((P/'witness-checks').glob('*.json'))];assert len(true)==1600
    add=collections.Counter();maps=collections.Counter()
    for t in true:
        add.update(t['counts']);maps.update({k:int(v>0) for k,v in t['counts'].items()})
    write(P/'witness-summary.json',dict(maps=1600,physics=read(P/'witness-proof.json'),frames=add,map_incidence=maps))
    natural=[read(f) for f in sorted((P/'natural').glob('*.json'))];assert len(natural)==153
    case_list=[];groups={}
    for group in ('failure','success'):
        group_rows=[z for z in natural if z['group']==group];count=collections.Counter();by_map=collections.Counter();base_mark=collections.Counter();select=[]
        for z in group_rows:
            freq=collections.Counter(z['counts']);records=z['records'];active=sum(r['repeats'] for r in records if r['data']['reason']==2)
            all4=sum(r['repeats'] for r in records if r['data']['reason']==2 and r['data']['all_stations_inside'])
            freq.update(honest_unrestricted_pair_domain=all4,active_only_after_pair_pruning=active-all4,distinct_states=len(records))
            seen=collections.Counter()
            for k in z['original_points'].values():
                r=records[k]['data'];seen.update(official=1,active=int(r['reason']==2),removed=int(r.get('retained_alt',False)),changed_target=int(r.get('reference_u_diff',False)),changed_move=int(r.get('reference_action_diff',False)))
            base_mark.update(seen);freq.update(official_points=seen['official'],official_affected=seen['removed'])
            if freq['length_changes']:
                e=Physical(json.loads(raw[z['index']]));aa=bytes.fromhex(z['actions']);flag={r['t']:r for r in records if r['data'].get('retained_alt')};dist_cache={};examples=[]
                for t,a in enumerate(aa):
                    if t in flag:
                        rec=flag[t];m,rows,_,pairs=query(bytes(e.memory),e.w,e.h,e.p,e.b,e.f,e.hp);mem=bytes(e.memory)
                        if mem not in dist_cache:dist_cache[mem]=bfs(fields(mem.decode(),e.w,e.b)[1],e.b)
                        ds=dist_cache[mem];loose=[r for r in rows if r[5]-r[4]+ds[r[1]]<=0];tight=[r for r in rows if r[6]]
                        assert {r[:2] for r in tight}<={r[:2] for r in loose}
                        if len(loose)<len(rows):freq['weaker_distance_prunes']+=rec['repeats']
                        tt,ww=rank(rows),rank(loose)
                        if tt and ww and tt[7]!=ww[7]:freq['weaker_move_change']+=rec['repeats']
                        if len(examples)<2 or (rec['data']['reference_action_diff'] and not any(q['action_changed'] for q in examples)):
                            examples.append(dict(t=t,memory=mem.decode(),p=e.p,b=e.b,w=e.w,h=e.h,f=e.f,hp=e.hp,possible_pairs=pairs,
                                action_changed=rec['data']['reference_action_diff'],no_final_cap=rank(rows),bounded=rank(tight),global_distance=rank(loose),
                                rejected=[r for r in rows if not r[6]],topological=len(rows),kept=len(tight),suffix_relaxed_kept=len(loose)))
                    e.move(a)
                    if t>=max(flag):break
                select.append(z['index']);case_list.append(dict(index=z['index'],geometry=z['geometry'],tier=z['tier'],group=group,counts=freq,examples=examples))
            count.update(freq);by_map.update({k:int(v>0) for k,v in freq.items()})
        groups[group]=dict(maps=len(group_rows),ticks=count,by_map=by_map,original_points=base_mark,affected_indices=select)
    fail=groups['failure'];passed=fail['by_map']['length_changes']>=6
    write(P/'natural-summary.json',dict(groups=groups,physical_training_trigger=passed,required=6,actual=fail['by_map']['length_changes'],plan=sha(P/'plan.json')))
    write(P/'counterexamples.json',dict(affected=case_list))
    print('geometric gate',passed,fail['by_map'],'cases',fail['affected_indices'],flush=True)
if __name__=='__main__':main()
