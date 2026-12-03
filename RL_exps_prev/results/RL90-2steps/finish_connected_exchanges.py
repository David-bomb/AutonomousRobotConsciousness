"""Apply the registered incremental signal requirement and preserve the real prefix examples."""
from io import BytesIO
import json
from zipfile import ZipFile
import numpy as np
from prepare_wave3 import HERE,SURVEY,digest,encode,put
from pack_selection_runs import archive


def main():
    source=SURVEY/"connected-exchanges-2400.json";study=json.loads(source.read_bytes())
    older=[set(),set()]
    with ZipFile(HERE/"early-probe-training-labels.zip") as cache:
        for name in cache.namelist():
            i=int(name.rsplit("/",1)[-1].split(".")[0])
            with np.load(BytesIO(cache.read(name))) as d:
                for v,mask,own in zip(d["values"],d["legal"],d["own"]):
                    if mask.any() and v[0,own]==2 and v[2,own]<2 and v[2,mask].max()==2:
                        older[int(i%7==0)].add(i);break
    extra=[sorted(set(x)-base) for x,base in zip(study["hidden_geometries"][1],older)]
    enough=len(extra[0])>=15 and len(extra[1])>=3
    items=list((SURVEY/"connected-exchange-data").glob("*.json"));assert len(items)==2400
    archive("connected-exchange-labels",items)
    result=dict(original=[sorted(x) for x in older],new=extra,fit_another_head=enough,plan=digest(HERE/"connected-exchanges-plan.json"),
                data=digest(source),archive=digest(HERE/"connected-exchange-labels.zip"))
    put(SURVEY/"connected-exchanges-decision.json",encode(result));print(result,flush=True)


if __name__=="__main__":main()
