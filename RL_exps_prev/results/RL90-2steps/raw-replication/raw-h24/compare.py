"""Compute registered decisions from complete paired full starts; preserve single-intervention comparisons."""
import argparse,json,math
from collections import Counter
from common_run import *
FIRST=('893355101','893355102');EXTRA=tuple(str(893355000+i) for i in (111,112,113,114))
def mc(g,l):
    return min(1,2*sum(math.comb(g+l,k) for k in range(min(g,l)+1))/2**(g+l)) if g+l else 1.
def stats(rr,a,b):
    gain=[];loss=[];same=0
    for r in rr:
        x=r['arms'][a];y=r['arms'][b];delta=(x['status']=='SUCCESS')-(y['status']=='SUCCESS')
        if not delta:same+=1;continue
        (gain if delta>0 else loss).append(dict(bank=r['bank'],index=r['index'],geometry=r['geometry'],tier=r['tier'],a=x['status'],b=y['status'],
                        edits_a=[o['t'] for o in x['edits']],edits_b=[o['t'] for o in y['edits']]))
    return dict(gain=gain,loss=loss,same=same,net=len(gain)-len(loss),exact_two_sided=mc(len(gain),len(loss)))
def read_rows(b):
    rr=[read(f) for f in sorted((P/('physical-'+b)).glob('*.json'))];assert len(rr)==100
    for r in rr:r['bank']=b
    return rr
def summary(rr):
    return dict(maps=len(rr),totals={m:sum(r['arms'][m]['status']=='SUCCESS' for r in rr) for m in ('wave9','raw-H24','joint-H24')},
            by_tier={t:{m:sum(r['arms'][m]['status']=='SUCCESS' for r in rr if r['tier']==t) for m in ('wave9','raw-H24','joint-H24')} for t in sorted({r['tier'] for r in rr},key=str)},
            raw_vs_w9=stats(rr,'raw-H24','wave9'),raw_vs_joint=stats(rr,'raw-H24','joint-H24'),joint_vs_w9=stats(rr,'joint-H24','wave9'),
            changed={m:sum(r['arms'][m]['actions']!=r['arms']['wave9']['actions'] for r in rr) for m in ('raw-H24','joint-H24')},
            interventions={m:sum(len(r['arms'][m]['edits']) for r in rr) for m in ('raw-H24','joint-H24')})
def full(stage):
    banks=FIRST if stage=='primary' else EXTRA;parts={b:read_rows(b) for b in banks};by={b:summary(z) for b,z in parts.items()};all_=summary(sum(parts.values(),[]))
    passed=all_['raw_vs_w9']['net']>=4 and min(z['raw_vs_w9']['net'] for z in by.values())>=(0 if stage=='primary' else -4)
    dev=None
    if stage=='confirmation':dev=summary(read_rows('dev'));passed=passed and dev['totals']['raw-H24']>=87
    write(P/(stage+'-results.json'),dict(stage=stage,banks=by,combined=all_,dev=dev,passed=passed,freeze=sha(P/'freeze.json'),plan=sha(P/'protocol.json')))
    print(stage,all_['totals'],'passed',passed,flush=True)
def single():
    rr=[]
    for bank in FIRST:
        for r in read_rows(bank):
            z=read(P/('single-'+bank)/f"{r['index']:03}.json");assert z['geometry']==r['geometry']
            r['arms']['one']=z['arms']['one'];a=r['arms']['raw-H24'];b=r['arms']['one'];assert len(b['edits'])<=1
            if len(a['edits'])<=1:assert a['actions']==b['actions']
            else:
                aa=bytes.fromhex(a['actions']);bb=bytes.fromhex(b['actions']);split=a['edits'][1]['t']
                assert aa[:split]==bb[:split] and aa[split]!=bb[split]
            rr.append(r)
    out=dict(once_vs_w9=stats(rr,'one','wave9'),repeat_vs_once=stats(rr,'raw-H24','one'),once_success=sum(r['arms']['one']['status']=='SUCCESS' for r in rr),
             later_w9_changes=sum(len(r['arms']['raw-H24']['edits'])>1 for r in rr),all_first_changes=sum(bool(r['arms']['one']['edits']) for r in rr))
    write(P/'single-results.json',out);print('single',out['once_success'],out['repeat_vs_once']['net'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('primary','confirmation','single'));s=a.parse_args().stage
    single() if s=='single' else full(s)
