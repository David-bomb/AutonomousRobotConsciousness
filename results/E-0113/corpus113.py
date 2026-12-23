"""Freeze a geometry-disjoint round-robin split before sampling a single lesson."""
import hashlib
import json
from collections import Counter, defaultdict
import scope113 as s

SPLIT = s.HERE/'design/split.json'
FAMILIES=('baffles','caverns','chambers','estuaries','hubs','islands','mazes','rings','terraces','trees')
SALT='E-0113/2026-12-20/hold-10-per-family/v1'


def shape(rows):
    g = tuple(''.join('#' if x=='#' else '.' for x in row) for row in rows)
    ys = [i for i,t in enumerate(g) if '.' in t]
    xs = [i for t in g for i,c in enumerate(t) if c=='.']
    g = tuple(t[min(xs):max(xs)+1]for t in g[min(ys):max(ys)+1])
    sym = []
    for _ in range(4):
        sym.extend((g,g[::-1]))
        g = tuple(map(''.join,zip(*g[::-1])))
    return s.sha(s.pack(min(sym)))


def population(path):
    s.check(path in (s.TRAIN,s.DEV), 'role')
    all_rows = [json.loads(x)for x in s.data(path).splitlines()]
    size = 1000 if path==s.TRAIN else 100
    s.check(len(all_rows)==size==len({r['name'] for r in all_rows}) and
            Counter(r['family'] for r in all_rows)=={f:size//10 for f in FAMILIES},'panel size')
    for r in all_rows:
        s.check(set(r)=={'name','family','fuel','health','grid'} and
                ('train' in r['name'] if path==s.TRAIN else r['name'].startswith('e18-dev-')), 'row identity')
        g=r['grid']
        body=''.join(g)
        s.check(0<len(g)<=64 and 0<len(g[0])<=64 and all(len(t)==len(g[0])for t in g)
                and body.count('A')==body.count('B')==1 and set(body)<=set('ABFR#.')
                and 1<=r['fuel']<=100 and 1<=r['health']<=100, 'bad layout')
    return {r['name']:r for r in all_rows}


def roster(train):
    order = {}
    for f in FAMILIES:
        names = [k for k,v in train.items()if v['family']==f]
        order[f]=sorted(names,key=lambda k:s.sha((SALT+'/'+k).encode()))
    return dict(monitor=[order[f][j] for j in range(10) for f in FAMILIES],
                learn=[order[f][j] for j in range(10,100)for f in FAMILIES])


def split():
    train,dev=population(s.TRAIN),population(s.DEV)
    tr={k:shape(v['grid'])for k,v in train.items()}
    dv={k:shape(v['grid'])for k,v in dev.items()}
    s.check(not (train.keys()&dev.keys()) and len(set(tr.values()))==1000 and len(set(dv.values()))==100
            and not (set(tr.values())&set(dv.values())), 'overlap modulo D4 and border')
    table=roster(train)
    msg=dict(salt=SALT,panels=table,train=s.TRAIN_SHA,dev=s.DEV_SHA,dev_count=100,
             dev_overlap=0,geometry=tr,shapes='trim outer walls, ignore labels, all D4',
             scope='E-0093 only. Monitor held out from all fitting, including moved starts and hindsight.',
             code=s.sources('corpus113'))
    print(s.put(SPLIT,msg),len(table['learn']),len(table['monitor']))


def bank(which):
    s.check((which=='learn' and s.ROLE in ('train','test')) or
            (which=='monitor' and s.ROLE=='monitor'), 'split misuse')
    plan=s.read(SPLIT)
    raw=population(s.TRAIN)
    s.check(plan['train']==s.TRAIN_SHA and plan['dev']==s.DEV_SHA and plan['salt']==SALT
            and plan['panels']==roster(raw) and plan['dev_overlap']==0,'assignment')
    return [raw[k]for k in plan['panels'][which]]


if __name__=='__main__':
    s.install('split')
    split()
