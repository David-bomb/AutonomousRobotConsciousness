from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(path):return json.loads((HERE/path).read_bytes())
def ledger(path):
    return [json.loads(line) for line in (HERE/path).read_bytes().splitlines()]
def checksum(path):
    h=sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def compare(original,other):
    pairs=list(zip(original,other,strict=True))
    first=lambda s:min((x for x in (s['first_f'],s['first_r']) if x is not None),default=None)
    def count(sub):
        tab=Counter((int(a['outcome']=='SUCCESS'),int(b['outcome']=='SUCCESS')) for a,b in sub)
        return dict(n=len(sub),both_success=tab[1,1],gain=tab[0,1],loss=tab[1,0],both_failed=tab[0,0])
    same_contact=[];same_late=[]
    for a,b in pairs:
        t=first(a)
        if t is not None and t==first(b) and a['actions'][:t]==b['actions'][:t]:same_contact.append((a,b))
        t=a['activated']
        if t is not None and t==b['activated'] and a['actions'][:t]==b['actions'][:t]:same_late.append((a,b))
    by=Counter()
    for s in other:
        t=first(s);stage='none' if t is None else 'F' if s['first_f']==t else 'R'
        by[stage,'all']+=1;by[stage,'success']+=s['outcome']=='SUCCESS'
    return dict(paired=count(pairs),same_physical_first_contact=count(same_contact),same_late_entry=count(same_late),
        first_kind={k:[by[k,'success'],by[k,'all']] for k in ('none','F','R')},
        finish_without_R=sum(s['outcome']=='SUCCESS' and s['first_r'] is None for s in other),
        before_first_intervention=sum(bool(s['changes_before_contact']) for s in other))
