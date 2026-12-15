"""Independent explicit (previous cell,current cell) graph permits every ordinary legal move."""
from collections import Counter,deque
import json
from rev_banks import HERE,FRESH,FIT,VALID,rows,put
from contact_audit import Board
def possible(b,degrees,typ):
    queue=deque([(None,b.start)]);seen=set(queue)
    while queue:
        previous,current=queue.popleft()
        if current==b.goal:return True
        forced=False
        if previous is not None and previous!=current:
            fi=degrees[0][current]-degrees[0][previous];ri=degrees[1][current]-degrees[1][previous]
            forced=fi==1 and (typ=='any-F' or (ri==1 if typ=='joint' else ri!=1))
        for target in ([previous] if forced else b.edges[current]):
            pair=(current,target)
            if pair not in seen:seen.add(pair);queue.append(pair)
    return False
def main():
    model=json.loads((HERE/'structural-training.json').read_bytes());n=Counter()
    for s,shards in [('fit',FIT),('val',VALID)]:
        for j in shards:
            for r in rows(FRESH/f'{"train" if s=="fit" else "valid"}-{j:03}.jsonl')[::10]:
                b=Board(r);ds=[b.distance(b.sites[:2],set()),b.distance(b.sites[2:],set())]
                ans=[int(possible(b,ds,t)) for t in ('joint','fuel-only','any-F')];assert ans==model['masks'][r['geometry']];n[s]+=1
    put(HERE/'structural-independent.json',dict(maps=n,rules_checked=3,graph='All legal unforced moves (including blocked attempts); after observed growth the exact previous cell is the only successor, unless B has already been reached. Agreement to the projected directed-edge BFS on every tenth row of each fit and validation shard.'))
if __name__=='__main__':main()
