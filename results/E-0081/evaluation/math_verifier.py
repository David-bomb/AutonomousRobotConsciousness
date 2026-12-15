"""V81-M checks the native binary32 scale curve independently of trajectory data."""
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import scale81


def winner(d,g,ids,c):
    z={int(i):np.float32(np.float32(np.float32(c)*np.float32(d[i]))+(np.float32(.8) if i==g else np.float32(0))) for i in ids}
    m=max(z.values());return min(i for i,v in z.items() if v==m)


def main():
    out=HERE/"V81-M";out.mkdir(exist_ok=False);records=[];tests=0;ties=[]
    for g,a in ((0,1),(3,2)):
        for residual in (1.,-1.,.125,-.125,0.):
            d=np.zeros(8,np.float32);d[a]=residual;ids=np.array(sorted([g,a]))
            records.append((f"{g}/{a}/{residual}",d,g,ids))
            for sign in (-1,1):
                tr=scale81.intervals(d,g,ids,sign)
                if residual*sign>0:
                    t=np.float32(.8/abs(residual));bits=int(t.view(np.uint32))
                    for raw in range(bits-128,bits+129):
                        c=np.array(raw,dtype=np.uint32).view(np.float32)*sign
                        got=winner(d,g,ids,c);count=sum(dd for b,dd in tr["events"] if b<=raw)
                        assert int(got!=g)==count;tests+=1
                    ties.append(dict(base=g,alternate=a,sign=sign,selected=winner(d,g,ids,np.float32(t*sign))))
                else:assert not tr["events"]
    fitted,_,_=scale81.calibrate(records)
    for k,data in fitted.items():
        assert sum(winner(d,g,ids,data["c"])!=g for n,d,g,ids in records)==data["count"]
    d=np.zeros(8,np.float32);d[1]=1.;d[2]=np.nextafter(np.float32(1.),np.float32(2.))
    # Search nearby positive floats for rounded products that tie at a lower physical index.
    example=None
    for base in (1.3,1.5,1.9,3.8):
        for mant in np.arange(np.float32(base).view(np.uint32),np.float32(base).view(np.uint32)+4096,dtype=np.uint32):
            c=mant.view(np.float32);z=scale81.logits(d,0,np.array([0,1,2]),c)
            if z[1]==z[2]:example=dict(scale=float(c),id=int(z.argmax()),values=[float(z[1]),float(z[2])]);break
        if example:break
    if not example:
        # Products just above a power of two have a wider local rounding cell than those of the inputs.
        d[1]=np.float32(1.7);d[2]=np.nextafter(d[1],np.float32(2.))
        for mant in np.arange(np.float32(1.3).view(np.uint32),np.float32(1.3).view(np.uint32)+4096,dtype=np.uint32):
            c=mant.view(np.float32);z=scale81.logits(d,0,np.array([0,1,2]),c)
            if z[1]==z[2]:example=dict(scale=float(c),id=int(z.argmax()),values=[float(z[1]),float(z[2])]);break
    assert example
    r=dict(local_comparisons=tests,ties=ties,calibrations=fitted,alternate_tie=example)
    (out/"result.json").write_text(json.dumps(r,indent=2),encoding="utf-8");print(tests,example)


if __name__=="__main__":main()
