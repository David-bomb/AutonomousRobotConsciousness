"""Prospective physical selection and testing with a single start and no delayed physical actions."""
import argparse,json
from banks_delay import HERE
from physical_delay import run
from infer_delay import CONFIGS,adjust
def main():
    p=argparse.ArgumentParser();p.add_argument('bank');p.add_argument('offset',type=int);p.add_argument('stride',type=int);p.add_argument('--scale',default='large');p.add_argument('--tiers');a=p.parse_args();bank=a.bank
    if bank in ('first','second'):entries=json.loads((HERE/'freeze.json').read_bytes())['entries'];tag='student'
    elif bank=='pick':entries=json.loads((HERE/'pick-register.json').read_bytes())['entries'];tag='student'
    else:
        entries={arm+'-'+k:[a.scale+'-'+arm,k] for arm in ('zero','dense') for k in CONFIGS};tag='student-'+a.scale
    def act(n,v,h,q):return int(q.argmax()) if n=='wave9' else adjust(*entries[n],v,h,q)
    tiers=[int(t)-1 for t in a.tiers.split(',')] if a.tiers else None
    order=[i+25*tiers[(j+i)%len(tiers)] for i in range(25) for j in range(len(tiers))] if tiers else None
    run(bank,['wave9',*entries],act,tag,a.offset,a.stride,order)
if __name__=='__main__':main()
