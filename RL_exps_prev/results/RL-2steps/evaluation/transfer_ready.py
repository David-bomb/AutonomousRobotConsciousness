"""Close the preregistered zero-shot stage only after replay of all 800 new-physics trips."""
from datetime import datetime,timezone
import json
from paired import BANKS, HERE, MODELS, banks, load_condition, object_hash, persist

if __name__=="__main__":
    rows=banks()
    checked={}
    for arm in MODELS:
        items=load_condition(arm+"-original-p2",rows)
        checked[arm]=dict(rows=len(items),weights=items[0]["weights"],rows_sha256=object_hash(items),
                          successes={split:sum(r["outcome"]=="SUCCESS" and r["split"]==split for r in items) for split in BANKS})
    path=HERE/"transfer-ready.json"
    now=json.loads(path.read_bytes())["utc"] if path.exists() else datetime.now(timezone.utc).isoformat()
    receipt=dict(utc=now,period=2,replayed=sum(v["rows"] for v in checked.values()),models=checked)
    persist(path,receipt)
    print(json.dumps(receipt))
