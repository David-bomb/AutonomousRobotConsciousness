from common import HERE,SHARED,read,restore,proposals,sha,write,importlib
from evidence import reflect
import numpy as np
def main():
    s=importlib.util.spec_from_file_location("original_shared_draw",SHARED/"core.py");parent=importlib.util.module_from_spec(s);s.loader.exec_module(parent)
    cases=[]
    for p in sorted((HERE/"pilot").glob("*.json")):
        r=read(p)
        if r["status"]!="measured" or len(cases)>=64:continue
        v=restore(r["view"]);old=tuple(r["previous"])
        for orient in range(4):
            vv=reflect(v,orient);a,sa,va=proposals.draw(vv,old,16,True);b,sb,vb=parent.draw(vv,old,16,True)
            assert a==b and np.array_equal(sa,sb) and np.array_equal(va,vb)
            cases.append([r["name"],orient,len(a)])
    write(HERE/"draw-audit.json",dict(cases=cases,exact=len(cases),source=sha(SHARED/"core.py"),
          binary=sha(HERE/"world_draw.dll"),checksum_matches=sha(HERE/"world_draw.dll")==sha(SHARED/"native/world_draw.dll")))
    print("portable proposals matched",len(cases),flush=True)
if __name__=="__main__":main()
