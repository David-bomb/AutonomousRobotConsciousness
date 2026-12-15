"""Pair-tested development decisions on baseline failures and successes matched within each tier."""
import argparse,json
from banks_delay import HERE,save
from physical_delay import run
from infer_delay import adjust
from analyze_rides import results
KEYS=('early-strict','early','required','required-reserve','strict','moderate','crisis','confirmed','early-vote','corroborated')
def register():
    rows=results(HERE/'runs-oracle-development-a');order=[]
    for r in rows:
        if r['trips']['wave9']['outcome']=='SUCCESS':continue
        pool=[s for s in rows if s['tier']==r['tier'] and s['trips']['wave9']['outcome']=='SUCCESS' and s['index'] not in order]
        near=min(pool,key=lambda s:(s['family']!=r['family'],abs(s['index']-r['index'])));order.extend((r['index'],near['index']))
    save(HERE/'target-development.json',dict(bank='development-a',indices=order,selection='All failures of frozen wave9 and a distinct same-tier successful map, preferentially same generator family. Family is used only by this development sampler.'))
    return order
def main():
    p=argparse.ArgumentParser();p.add_argument('prefix');p.add_argument('offset',type=int);p.add_argument('stride',type=int);a=p.parse_args();r=HERE/'target-development.json';order=json.loads(r.read_bytes())['indices'] if r.is_file() else register()
    keys=('early','required','confirmed','early-vote','corroborated','unanimous','before-veto') if a.prefix.startswith('pair-m') else KEYS
    entries={arm+'-'+k:(a.prefix+'-'+arm,k) for arm in ('zero','dense') for k in keys}
    def act(n,v,h,q):return int(q.argmax()) if n=='wave9' else adjust(*entries[n],v,h,q)
    run('development-a',['wave9',*entries],act,'focus-'+a.prefix,a.offset,a.stride,order)
if __name__=='__main__':main()
