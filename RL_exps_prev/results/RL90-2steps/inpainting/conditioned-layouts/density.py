from common import HERE,FRESH,FAMILIES,split,write,sha
from collections import defaultdict
import json
import numpy as np

def main():
    observed=defaultdict(list)
    for path in sorted(FRESH.glob("train-*.jsonl")):
        for line in path.read_bytes().splitlines():
            r=json.loads(line)
            if split(r["geometry"])!="train":continue
            b=np.array([[c!="#" for c in s] for s in r["grid"]]);h,w=b.shape
            odd=int(b[1:-1:2,1:-1:2].size)
            doors=int(b[1:-1:2,2:-1:2].sum()+b[2:-1:2,1:-1:2].sum())
            observed[r["family"]].append((doors-odd+1)/odd)
    vals=np.array([np.quantile(observed[f],np.linspace(0,1,101)) for f in FAMILIES],np.float32)
    vals.astype("<f4").tofile(HERE/"density.bin")
    write(HERE/"density.json",dict(counts={k:len(v) for k,v in observed.items()},quantiles={f:vals[i,[0,25,50,75,100]].tolist() for i,f in enumerate(FAMILIES)},sha=sha(HERE/"density.bin")))
if __name__=="__main__":main()
