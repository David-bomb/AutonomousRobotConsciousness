"""Verify the stored boundary against both the local result and the corresponding historical reference."""
from activation112 import *
import activation112 as panels
def certified(mode):
    base=X/'local'/('RN49-'+mode)
    cfg=read(base/'registration.json')
    ident=dict(registration=digest(base/'registration.json'),branch=base.name,parent=cfg['parent'],budget=cfg['cfg']['budget'],seed=cfg['seed'],unit='groups',width=4)
    m,st,tape,detail=load(base,ident)
    closure=read(base/'closure.json')
    anchor=read(T110/'runs/RN49-hist/closed.json')['points']['1024']['parts']
    same={k:h==m['parts'][k] for k,h in anchor.items()}
    require(set(same)==set(st)==set(m['parts']) and all(m['parts'][k]==fingerprint(v) for k,v in st.items()),'actual RN49 parts')
    require(closure['key']==m['semantic'] and closure['parts']==same and closure['summary']['weights']==m['weights'],'RN49 boundary')
    require((mode=='pre' and all(same.values())) or (mode=='strict' and {k for k,s in same.items() if not s}=={'net','adam'}),'deviation')
    return m,st['net']
if __name__=='__main__':
    panels.rn_input=certified
    root=numeric_dir()
    save(root/'boundary.json',dict(validator=digest(Path(__file__)),modes={side:receipt(certified(side)[0]) for side in ['pre','strict']}))
    for k in sys.argv[1].split(','):panel_anchor(k)
