import argparse
from physical_delay import run
from pair_policy import PHASES,decide
def main():
    p=argparse.ArgumentParser();p.add_argument('bank');p.add_argument('prefix');p.add_argument('offset',type=int);p.add_argument('stride',type=int);a=p.parse_args()
    entries={arm+'-'+key:(a.prefix+'-'+arm,key) for arm in ('zero','dense') for key in PHASES}
    def act(n,v,h,q):return int(q.argmax()) if n=='wave9' else decide(*entries[n],v,h,q)
    run(a.bank,['wave9',*entries],act,'phase-'+a.prefix,a.offset,a.stride)
if __name__=='__main__':main()
