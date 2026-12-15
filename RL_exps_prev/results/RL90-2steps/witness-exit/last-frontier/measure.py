"""Measure the necessary certificate on every training geometry and authentic W9 late trips."""
import argparse,collections,hashlib,json,zipfile
from base import *
from proof import DIR,Physical,graph,bfs
from frontier import query,rank
def truth_context(row,witness):
    full=''.join(row['grid']);w=len(row['grid'][0]);links=graph(full,w);sites=[p for p,c in enumerate(full) if c in 'FR'];goal=full.index('B')
    return links,{s:bfs(links,s) for s in sites},sites,goal,witness['constructed']
def outside_truth(links,cc,b):
    dist=[10000]*len(cc);dist[b]=0;q=collections.deque([b])
    while q:
        p=q.popleft()
        for _,v in links[p]:
            if not cc[v] and dist[v]==10000:dist[v]=dist[p]+1;q.append(v)
    return dist
def verify_true(m,rr,cc,pp,ctx):
    links,ds,sites,B,constructed=ctx
    if m[0]==0:return (0,0,0)
    pool={(i,j) for i,j,d,L in pp}
    assert all((pair['i'],pair['j']) in pool for pair in constructed)
    if m[0]!=2:return (0,0,0)
    rb={(x[0],x[1]):x for x in rr};out=outside_truth(links,cc,B);num=diag=clear=0
    for pair in constructed:
        j=pair['j'];assert cc[j] and not cc[B];found=0;mark=1<<sites.index(j)
        for u,on in enumerate(cc):
            if not on:continue
            for a,v in links[u]:
                if cc[v] or ds[j][u]+1+out[v]!=pair['jB']:continue
                found+=1;z=rb.get((u,v));assert z is not None and z[6]&mark,(u,v,a,pair,m)
                num+=1;diag+=a>=4;clear+=z[8]>0
        assert found,(m,pair)
    return num,diag,clear
def describe(m,rr,cc,pairs):
    data=dict(reason=m[0],K=m[4],possible_pairs=m[1],outside_second=m[3],all_stations_inside=m[6]==0 if m[0]!=0 else None)
    if m[0]!=2:return data
    strict=[r for r in rr if r[6]];deny=[r for r in rr if not r[6]]
    assert strict
    u0={r[0] for r in rr};u1={r[0] for r in strict};ug={r[0] for r in rr if r[10]};us={r[0] for r in strict if r[10]}
    br=rank(rr);sr=rank(strict);rt0=rank(rr,11);rt1=rank(strict,11)
    def compact(z):return list(z) if z is not None else None
    data.update(top=len(rr),strict=len(strict),removed=len(deny),removed_u=len(u0-u1),reachable_removed_u=len(ug-us),
        reachable_kept_u=len(us),retained_alt=bool(strict and deny),reference=compact(br),bounded=compact(sr),round_reference=compact(rt0),round_bounded=compact(rt1),
        reference_u_diff=bool(br and sr and br[0]!=sr[0]),reference_action_diff=bool(br and sr and br[7]!=sr[7]),
        unknown_diagonal=m[8],known_destination=m[9],reachable=m[10],round_trip=m[11])
    return data
def fixture(e,m,rr,pairs):
    return dict(mem=bytes(e.memory).decode(),w=e.w,h=e.h,p=e.p,b=e.b,f=e.f,hp=e.hp,t=e.t,
        official=dict(meta=list(m),pairs=pairs,rows=rr))
def witness_measure(i,row):
    wit=read(P/'witnesses'/f'{i:04}.json');ctx=truth_context(row,wit);counts=collections.Counter();samples=[];best=None
    for pair in wit['constructed']:
        aa=bytes.fromhex(pair['actions']);tt=pair['Ai']+pair['ij'];e=Physical(row);at={tt,len(aa)-1,*range(tt,len(aa),4)}
        for k,a in enumerate(aa):
            if k in at:
                m,rr,cc,pp=query(bytes(e.memory),e.w,e.h,e.p,e.b,e.f,e.hp);n,d,uc=verify_true(m,rr,cc,pp,ctx)
                counts.update(frames=1,active=int(m[0]==2),true_arcs=n,true_diag=d,true_diagonal_unknown_clearance=uc,goal_inside=int(m[0]==0),possible_second_outside=int(m[0]==1))
                if m[0]==2:
                    counts.update(active_pruned=int(m[7]<m[5]),top_arcs=m[5],retained_arcs=m[7],unknown_corner_edges=m[8],known_outside_dest=m[9])
                    if i%80==0 and (best is None or m[4]>best[0]):best=(m[4],fixture(e,m,rr,pp))
                if m[0]==2 and (m[5]!=m[7] or uc) and len(samples)<3:samples.append(dict(t=k,constructed_j=pair['j'],public_counts=m,arcs=n,diagonal=d))
            e.move(a)
    return dict(index=i,geometry=row['geometry'],counts=counts,examples=samples,wide=best[1] if best else None)
def natural_measure(i,row,group):
    wit=read(P/'witnesses'/f'{i:04}.json');ctx=truth_context(row,wit)
    if (P/'source-material.zip').exists():
        with zipfile.ZipFile(P/'source-material.zip') as source:
            ref=json.loads(source.read(f'points/{i:04}.json'));trip=json.loads(source.read(f'paths/{i:04}.json'))
    else:
        ref=read(CORE/'survey/late-reflection-data'/f'{i:05}.json');trip=read(CORE/'survey/router-trips'/(row['name']+'.0.json'))
    aa=bytes.fromhex(trip['actions'])
    assert trip['geometry']==ref['geometry']==row['geometry'] and ref['label']==group
    original={x['step'] for x in ref['measured']};marked={};e=Physical(row);cache={};counts=collections.Counter();records=[];best=None;initial=None
    for t,a in enumerate(aa):
        if len(e.s)==2:
            if initial is None:initial=t;assert t==ref['first_both']
            k=(bytes(e.memory),e.p,e.f,e.hp)
            if k not in cache:
                m,rr,cc,pp=query(k[0],e.w,e.h,e.p,e.b,e.f,e.hp);n,d,uc=verify_true(m,rr,cc,pp,ctx)
                z=describe(m,rr,cc,pp);z.update(true_arcs=n,true_diag=d,true_corner=uc);cache[k]=len(records);records.append(dict(t=t,position=e.p,f=e.f,hp=e.hp,data=z,repeats=0))
                if m[0]==2 and (best is None or (m[4],m[5])>best[0]):best=((m[4],m[5]),fixture(e,m,rr,pp))
            rec=records[cache[k]];z=rec['data'];rec['repeats']+=1
            counts.update(ticks=1,active=int(z['reason']==2),goal_inside=int(z['reason']==0),possible_second_outside=int(z['reason']==1),length_changes=int(z.get('retained_alt',False)),
                eliminated_sources=int(bool(z.get('removed_u'))),operational_sources=int(bool(z.get('reachable_removed_u') and z.get('reachable_kept_u'))),
                reference_sources=int(z.get('reference_u_diff',False)),reference_commands=int(z.get('reference_action_diff',False)))
            if t in original:marked[str(t)]=cache[k]
        e.move(a)
    assert e.state==trip['outcome']==ref['outcome'] and e.t==trip['steps'] and e.t==ref['steps'] and initial is not None
    return dict(index=i,group=group,geometry=row['geometry'],tier=row['tier'],status=e.state,steps=e.t,first_both=initial,actions=trip['actions'],counts=counts,records=records,original_points=marked,wide=best[1] if best else None)
def main(mode,offset,stride):
    lines=(P/'train-1600.jsonl').read_bytes().splitlines()
    if (P/'source-material.zip').exists():
        with zipfile.ZipFile(P/'source-material.zip') as source:sample=json.loads(source.read('sample.json'))
    else:sample=read(CORE/'late-reflection-sample.json')
    dest=P/('witness-checks' if mode=='witness' else 'natural');dest.mkdir(exist_ok=True)
    ids=list(range(1600)) if mode=='witness' else sorted(map(int,sample))
    for idx in ids[offset::stride]:
        f=dest/f'{idx:04}.json'
        if f.exists():continue
        row=json.loads(lines[idx]);z=witness_measure(idx,row) if mode=='witness' else natural_measure(idx,row,sample[str(idx)]);write(f,z)
    print(mode,offset,'complete',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=('natural','witness'));a.add_argument('--offset',type=int,default=0);a.add_argument('--stride',type=int,default=1);z=a.parse_args();main(z.mode,z.offset,z.stride)
