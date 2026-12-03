"""Post-freeze training-only upper bound for mandatory inverse rules, ignoring resource exhaustion."""
from collections import Counter,defaultdict,deque
import json
from rev_banks import HERE,FIT,VALID,FRESH,rows,put,sha
from contact_audit import Board
def go(b,ds,rule):
    todo=deque([b.start]);seen={b.start}
    while todo:
        p=todo.popleft()
        for q in b.edges[p]:
            if q==p or q in seen:continue
            if q==b.goal:return True
            f_up=ds[0][q]>ds[0][p];r_up=ds[1][q]>ds[1][p]
            trigger=f_up and (rule=='any-F' or (r_up if rule=='joint' else not r_up))
            if not trigger:seen.add(q);todo.append(q)
    return False
def main():
    assert (HERE/'freeze.json').is_file();counts=defaultdict(lambda:defaultdict(Counter));out={}
    for stage,shards in [('fit',FIT),('val',VALID)]:
        for j in shards:
            for r in rows(FRESH/f'{"train" if stage=="fit" else "valid"}-{j:03}.jsonl'):
                b=Board(r);ds=[b.distance(b.sites[:2],set()),b.distance(b.sites[2:],set())]
                reachable={k:go(b,ds,k) for k in ('joint','fuel-only','any-F')}
                start_B_bound=ds[0][b.goal]>ds[0][b.start]+1
                assert not start_B_bound or not reachable['any-F']
                for t in (r['tier'],'all'):
                    a=counts[stage][t];a['maps']+=1;a['any-F_impossible_from_endpoint_readings_alone']+=start_B_bound
                    for k,v in reachable.items():a[k+'_optimistically_reachable']+=v
                out[r['geometry']]=[int(reachable[k]) for k in ('joint','fuel-only','any-F')]
    put(HERE/'structural-training.json',dict(scope='Post-freeze training and internal validation only, no held geometry. Purely spatial upper bound with unlimited resources and arbitrary choices at unforced states. Does not affect candidate weights or thresholds.',counts=counts,order=['joint','fuel-only','any-F'],masks=out,seal=sha(HERE/'seal.json'),
        proof='Every nonterminal triggering movement must be followed by the exact inverse. Erase these two-edge excursions from a successful walk. The projected walk still starts at A and ends at B, and it uses only nontriggering edges except the final arrival at B. Resource changes during erased excursions are irrelevant to the necessary spatial condition. Directed BFS includes any final edge to B.'))
    print({s:d['all'] for s,d in counts.items()},flush=True)
if __name__=='__main__':main()
