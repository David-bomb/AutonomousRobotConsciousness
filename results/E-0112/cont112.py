"""M-09. Collect alternative returns on historical W48's own greedy prefixes. Never a source of inputs for A or B."""
from reencode112 import *
LABEL='continuations'
def collect():
    cpu_only()
    k=LABEL
    root=fork_root(k,True)
    actor=PV[k]
    require(actor=='W48' and ORDER[k]==(20,None),'source and block')
    spec=dict(key=k,actor=digest(checked_index()[actor]),views=digest(profile_base(k,True)/'verified.json'),
              encoding=digest(encroot(k,True)/'verified.json'),train=digest(CASES),archive=digest(A/'seal.json'),
              rule='diagnostic only. W48 after synthesis. Same 960 native maps, original GAP and mask, own continuations.')
    reg=pin(root,spec,CODE_RE+[Path(__file__)])
    if not (root/'verified.json').is_file():
        with patch.object(forks,'view_data',lambda k0,arm:canonical(k0,'hist')):
            payload,details=forks.prepare_forks(k,'diagnostic',archival(actor),read(CASES)['native'],root/'hist')
        h=save(root/'data.z',zlib.compress(encode_material(payload),4))
        save(root/'verified.json',dict(registration=reg,data=h,detail=details))
    canonical_targets(k,'hist')
    print(k,read(root/'verified.json')['detail'])
if __name__=='__main__':collect()
