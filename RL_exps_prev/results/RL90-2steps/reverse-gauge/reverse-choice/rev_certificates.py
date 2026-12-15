"""Explicit legal cell paths for every rare positive of the post-freeze joint geometry bound."""
from collections import deque
import json
from rev_banks import HERE,FRESH,FIT,VALID,rows,put
from contact_audit import Board
def path(b,ds):
    origin=(None,b.start);queue=deque([origin]);parent={origin:None}
    while queue:
        state=queue.popleft();old,p=state
        if p==b.goal:
            aa=[]
            while parent[state] is not None:
                state,move=parent[state];aa.append(move)
            return bytes(reversed(aa))
        triggered=old is not None and ds[0][p]-ds[0][old]==1 and ds[1][p]-ds[1][old]==1
        for a,q in enumerate(b.edges[p]):
            if q==p or (triggered and q!=old):continue
            ns=p,q
            if ns not in parent:parent[ns]=(state,a);queue.append(ns)
    raise ValueError('missing positive geometry certificate')
def main():
    records=json.loads((HERE/'structural-training.json').read_bytes())['masks'];out=[]
    for stage,shards in [('fit',FIT),('val',VALID)]:
        for j in shards:
            for r in rows(FRESH/f'{"train" if stage=="fit" else "valid"}-{j:03}.jsonl'):
                if not records[r['geometry']][0]:continue
                b=Board(r);ds=[b.distance(b.sites[:2],set()),b.distance(b.sites[2:],set())];aa=path(b,ds);prev=None;p=b.start
                for a in aa:
                    q=b.edges[p][a];assert q!=p and p!=b.goal
                    if prev is not None and ds[0][p]>ds[0][prev] and ds[1][p]>ds[1][prev]:assert q==prev
                    prev,p=p,q
                assert p==b.goal;out.append(dict(stage=stage,shard=j,geometry=r['geometry'],actions=aa.hex(),length=len(aa)))
    assert len(out)==sum(m[0] for m in records.values())
    put(HERE/'joint-geometry-certificates.json',dict(ordinary_actions_optimistic=True,resources_unlimited=True,records=out))
if __name__=='__main__':main()
