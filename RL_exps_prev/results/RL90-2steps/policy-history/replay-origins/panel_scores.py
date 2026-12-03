from collections import Counter,defaultdict
import numpy as np
from common import HERE,read,write,restore,q9
from controller import CONFIG,choose
from evidence import MODES

def main():
    model=read(HERE/"return-head.json");coef=tuple(np.asarray(model[k]) for k in ("center","scale","weights"))
    source=read(HERE/"service-panel.json");methods=defaultdict(Counter);cases={}
    for name,geom,h in source["records"]:
        z=read(HERE/"service-panel"/(name+".json"));v=restore(z["view"]);q=q9(v,tuple(z["previous"]));own=z["native"]
        vals={m:(np.asarray(f),n,ph) for m,(f,n,ph) in z["summaries"].items()};base=z["branches"][str(own)]
        for m in MODES:
            for g in CONFIG:
                k=m+"/"+g;a=choose(v,q,m,g,vals,coef);alt=z["branches"][str(a)]
                delta=int(alt["outcome"]=="SUCCESS")-int(base["outcome"]=="SUCCESS")
                c=methods[k];c["changed"]+=a!=own;c["gains"]+=delta>0;c["losses"]+=delta<0;c["first_delta"]+=int(bool(alt["first"]))-int(bool(base["first"]))
                if delta:cases.setdefault(k,[]).append([name,own,a,delta])
    write(HERE/"service-panel-scores.json",dict(methods=methods,cases=cases))
if __name__=="__main__":main()
